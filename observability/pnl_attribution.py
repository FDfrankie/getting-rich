from __future__ import annotations

import logging
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)


_P670_PNL_ATTRIBUTION_HARDENING = True


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_utc(raw: Any) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _norm_sym(sym: Any) -> str:
    s = str(sym or "").strip().upper().split(":")[0]
    return s.replace("/", "").replace("-", "")


def _load_btc_daily_returns(market_cache_dir: Path | None) -> pd.Series:
    if market_cache_dir is None or not market_cache_dir.is_dir():
        return pd.Series(dtype=float)
    cand = market_cache_dir / "BTCUSDT_1d_1500.csv"
    if not cand.is_file():
        matches = sorted(market_cache_dir.glob("BTCUSDT_1d_*.csv"))
        cand = matches[-1] if matches else cand
    if not cand.is_file():
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(cand)
        ts_col = "OpenTime" if "OpenTime" in df.columns else ("open_time" if "open_time" in df.columns else df.columns[0])
        c_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else df.columns[4])
        idx = pd.to_datetime(pd.to_numeric(df[ts_col], errors="coerce"), unit="ms", utc=True, errors="coerce").dt.normalize()
        close = pd.to_numeric(df[c_col], errors="coerce")
        s = pd.Series(close.to_numpy(dtype=float), index=idx).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.pct_change().dropna()
    except Exception as _exc:
        _logger.debug("BTC daily return load skipped in pnl_attribution: %s", _exc)
        return pd.Series(dtype=float)


def _load_symbol_btc_betas(market_cache_dir: Path | None, symbols: set[str]) -> dict[str, float]:
    betas: dict[str, float] = {s: (1.0 if s == "BTCUSDT" else 1.15) for s in symbols}
    btc_r = _load_btc_daily_returns(market_cache_dir)
    if btc_r.empty or market_cache_dir is None:
        return betas
    btc_var = float(btc_r.tail(90).var(ddof=1))
    if not math.isfinite(btc_var) or btc_var <= 1e-12:
        return betas
    for sym in symbols:
        if sym == "BTCUSDT":
            betas[sym] = 1.0
            continue
        try:
            sym_closes = _load_symbol_daily_closes(market_cache_dir, sym)
            if sym_closes.empty:
                continue
            sr = sym_closes.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
            aligned = pd.concat([sr.rename("s"), btc_r.rename("b")], axis=1, sort=False).dropna().tail(90)
            if len(aligned) >= 20:
                cov_sb = float(aligned["s"].cov(aligned["b"]))
                bv = float(aligned["b"].var(ddof=1))
                if math.isfinite(cov_sb) and math.isfinite(bv) and bv > 1e-12:
                    betas[sym] = max(-0.5, min(3.0, cov_sb / bv))
        except Exception as _exc:
            _logger.debug("beta calc skipped for %s: %s", sym, _exc)
    return betas


def _load_symbol_daily_closes(market_cache_dir: Path | None, sym: str) -> pd.Series:
    if market_cache_dir is None or not market_cache_dir.is_dir():
        return pd.Series(dtype=float)
    cand = market_cache_dir / f"{sym}_1d_1500.csv"
    if not cand.is_file():
        matches = sorted(market_cache_dir.glob(f"{sym}_1d_*.csv"))
        cand = matches[-1] if matches else cand
    if not cand.is_file():
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(cand)
        ts_col = "OpenTime" if "OpenTime" in df.columns else ("open_time" if "open_time" in df.columns else df.columns[0])
        c_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else df.columns[4])
        idx = pd.to_datetime(pd.to_numeric(df[ts_col], errors="coerce"), unit="ms", utc=True, errors="coerce").dt.normalize()
        close = pd.to_numeric(df[c_col], errors="coerce")
        s = pd.Series(close.to_numpy(dtype=float), index=idx).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s
    except Exception as _exc:
        _logger.debug("daily close load skipped for %s: %s", sym, _exc)
        return pd.Series(dtype=float)


def _compute_dynamic_daily_beta_pnl(
    *,
    daily_qty_deltas: dict[str, dict[pd.Timestamp, float]],
    btc_r_series: pd.Series,
    market_cache_dir: Path | None,
    s_norm: pd.Timestamp,
    e_norm: pd.Timestamp,
    static_betas: dict[str, float],
    live_positions: dict[str, float] | None = None,
) -> tuple[float, bool, list[str]]:
    if btc_r_series.empty or len(btc_r_series) < 25 or not daily_qty_deltas:
        return 0.0, False, []
    day_idx = btc_r_series.loc[(btc_r_series.index >= s_norm) & (btc_r_series.index <= e_norm)].index
    if len(day_idx) == 0:
        return 0.0, False, []
    used_any = False
    total_beta_pnl = 0.0
    drift_symbols: list[str] = []
    btc_var_60 = btc_r_series.rolling(60, min_periods=20).var(ddof=1)
    for sym, deltas in daily_qty_deltas.items():
        if not deltas:
            continue
        closes = _load_symbol_daily_closes(market_cache_dir, sym)
        if closes.empty:
            continue
        all_days = sorted(set(day_idx) | set(closes.index) | set(deltas.keys()))
        idx_all = pd.DatetimeIndex(all_days)
        q_delta_s = pd.Series(0.0, index=idx_all)
        for dt_k, dq in deltas.items():
            if dt_k in q_delta_s.index:
                q_delta_s.loc[dt_k] += float(dq)
        qty_eod = q_delta_s.cumsum()
        if live_positions is not None:
            actual_qty = float(live_positions.get(sym, 0.0))
            orders_net = float(q_delta_s.sum())
            inv_drift = orders_net - actual_qty
            last_close = float(closes.dropna().iloc[-1]) if not closes.dropna().empty else 0.0
            if last_close > 0.0 and abs(inv_drift) * last_close >= 25.0:
                drift_symbols.append(sym)
            qty_eod = qty_eod - inv_drift
        close_aligned = closes.reindex(idx_all).ffill()
        exp_prev = (qty_eod.shift(1).fillna(0.0) * close_aligned.shift(1).fillna(0.0)).reindex(day_idx).fillna(0.0)
        if sym == "BTCUSDT":
            beta_prev = pd.Series(1.0, index=day_idx)
        else:
            sym_r = closes.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
            aligned_r = pd.concat([sym_r.rename("s"), btc_r_series.rename("b")], axis=1, sort=False).dropna()
            if len(aligned_r) >= 20:
                cov_60 = aligned_r["s"].rolling(60, min_periods=20).cov(aligned_r["b"])
                var_60 = btc_var_60.reindex(aligned_r.index).replace(0.0, np.nan)
                roll_b = (cov_60 / var_60).clip(-0.5, 3.0).shift(1)
                beta_prev = roll_b.reindex(day_idx).ffill().fillna(float(static_betas.get(sym, 1.15)))
            else:
                beta_prev = pd.Series(float(static_betas.get(sym, 1.15)), index=day_idx)
        btc_win = btc_r_series.reindex(day_idx).fillna(0.0)
        contrib = float((exp_prev * beta_prev * btc_win).sum())
        if math.isfinite(contrib):
            total_beta_pnl += contrib
            used_any = True
    return total_beta_pnl, used_any, sorted(drift_symbols)


def _compute_window_attribution(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    start_dt: datetime,
    end_dt: datetime | None = None,
    market_cache_dir: Path | None,
) -> dict[str, Any]:
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000) if end_dt is not None else None
    realized_gross_usdt = 0.0
    fee_drag_usdt = 0.0
    funding_carry_usdt = 0.0
    by_sym_realized: dict[str, float] = {}
    by_sym_notional: dict[str, float] = {}
    by_sym_dir_sign: dict[str, float] = {}
    event_count = 0

    if "exchange_income_events" in tables:
        if end_ms is not None:
            rows = conn.execute(
                "SELECT symbol, income_type, income, event_time_ms FROM exchange_income_events WHERE event_time_ms >= ? AND event_time_ms <= ?",
                (start_ms, end_ms),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT symbol, income_type, income, event_time_ms FROM exchange_income_events WHERE event_time_ms >= ?",
                (start_ms,),
            ).fetchall()
        event_count = len(rows)
        for r in rows:
            sym = _norm_sym(r["symbol"])
            itype = str(r["income_type"] or "").strip().upper()
            val = _safe_float(r["income"], 0.0)
            if itype == "REALIZED_PNL":
                realized_gross_usdt += val
                by_sym_realized[sym] = by_sym_realized.get(sym, 0.0) + val
            elif itype == "COMMISSION":
                fee_drag_usdt += val
            elif itype == "FUNDING_FEE":
                funding_carry_usdt += val

    maker_fee_usdt = 0.0
    taker_fee_usdt = 0.0
    maker_fills = 0
    taker_fills = 0
    slippage_is_cost_usdt = 0.0
    daily_qty_deltas: dict[str, dict[pd.Timestamp, float]] = {}
    if "orders" in tables:
        ord_rows = conn.execute(
            "SELECT exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, timestamp FROM orders "
            "WHERE UPPER(COALESCE(status, '')) IN ('FILLED', 'CLOSED', 'PARTIALLY_FILLED')"
        ).fetchall()
        idem_map: dict[str, float] = {}
        if "idempotent_orders" in tables:
            _i_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(idempotent_orders)").fetchall() if len(r) > 1}
            _ref_expr = "COALESCE(NULLIF(arrival_mid, 0), price)" if "arrival_mid" in _i_cols else "price"
            for ir in conn.execute(
                f"SELECT exchange_order_id, {_ref_expr} FROM idempotent_orders WHERE exchange_order_id IS NOT NULL AND {_ref_expr} > 0"
            ).fetchall():
                idem_map[str(ir[0])] = _safe_float(ir[1], 0.0)
        for o in ord_rows:
            odt = _parse_utc(o["timestamp"])
            if odt is None or (end_dt is not None and odt > end_dt):
                continue
            sym = _norm_sym(o["symbol"])
            px = _safe_float(o["price"], 0.0)
            amt = _safe_float(o["amount"], 0.0)
            side = str(o["side"] or "").upper()
            sign = 1.0 if side == "BUY" else (-1.0 if side == "SELL" else 0.0)
            if amt > 0.0 and sign != 0.0:
                d_key = pd.Timestamp(odt).normalize()
                sym_d = daily_qty_deltas.setdefault(sym, {})
                sym_d[d_key] = sym_d.get(d_key, 0.0) + (sign * amt)
            if odt < start_dt:
                continue
            cost = _safe_float(o["cost"], px * amt)
            if cost <= 0.0:
                cost = max(0.0, px * amt)
            fee = abs(_safe_float(o["fee"], 0.0))
            otype = str(o["order_type"] or "").upper()
            bps = (fee / cost * 10000.0) if (cost > 0.0 and fee > 0.0) else -1.0
            is_maker = (0.0 < bps < 3.5) or (bps <= 0.0 and otype == "LIMIT")
            if is_maker:
                maker_fills += 1
                maker_fee_usdt += fee
            else:
                taker_fills += 1
                taker_fee_usdt += fee
            by_sym_notional[sym] = by_sym_notional.get(sym, 0.0) + cost
            by_sym_dir_sign[sym] = by_sym_dir_sign.get(sym, 0.0) + sign * cost
            oid = str(o["exchange_order_id"] or "")
            if oid and oid in idem_map and px > 0.0 and idem_map[oid] > 0.0:
                req_px = idem_map[oid]
                raw_bps = ((px - req_px) / req_px * 10000.0) if side == "BUY" else ((req_px - px) / req_px * 10000.0)
                if math.isfinite(raw_bps) and abs(raw_bps) <= 500.0:
                    slippage_is_cost_usdt += cost * (raw_bps / 10000.0)

    if event_count == 0 and "trade_logs" in tables:
        tl_rows = conn.execute("SELECT symbol, action, side, price, amount, pnl, timestamp FROM trade_logs").fetchall()
        for tr in tl_rows:
            tdt = _parse_utc(tr["timestamp"])
            if tdt is None or tdt < start_dt or (end_dt is not None and tdt > end_dt):
                continue
            pv = _safe_float(tr["pnl"], 0.0)
            if pv != 0.0:
                sym = _norm_sym(tr["symbol"])
                realized_gross_usdt += pv
                by_sym_realized[sym] = by_sym_realized.get(sym, 0.0) + pv
        if fee_drag_usdt == 0.0 and (maker_fee_usdt + taker_fee_usdt) > 0.0:
            fee_drag_usdt = -(maker_fee_usdt + taker_fee_usdt)
            realized_gross_usdt -= fee_drag_usdt

    s_norm = pd.Timestamp(start_dt).normalize()
    e_norm = pd.Timestamp(end_dt).normalize() if end_dt is not None else pd.Timestamp.now(tz="UTC").normalize()
    btc_r_series = _load_btc_daily_returns(market_cache_dir)
    if not btc_r_series.empty:
        if end_dt is not None:
            btc_sub = btc_r_series.loc[(btc_r_series.index >= s_norm) & (btc_r_series.index <= e_norm)]
        else:
            btc_sub = btc_r_series.loc[btc_r_series.index >= s_norm]
        btc_cum_ret = float((1.0 + btc_sub).prod() - 1.0) if not btc_sub.empty else 0.0
    else:
        btc_cum_ret = 0.0
    betas = _load_symbol_btc_betas(market_cache_dir, set(by_sym_realized.keys()) | set(by_sym_dir_sign.keys()) | set(daily_qty_deltas.keys()))

    live_positions: dict[str, float] | None = None
    if "positions" in tables and (end_dt is None or (datetime.now(timezone.utc) - end_dt).total_seconds() <= 3600.0):
        live_positions = {}
        try:
            for pr in conn.execute("SELECT symbol, side, contracts FROM positions").fetchall():
                psym = _norm_sym(pr["symbol"])
                pside = str(pr["side"] or "").strip().upper()
                pqty = abs(_safe_float(pr["contracts"], 0.0))
                if pqty > 0.0:
                    psign = 1.0 if pside in ("LONG", "BUY") else (-1.0 if pside in ("SHORT", "SELL") else 0.0)
                    live_positions[psym] = live_positions.get(psym, 0.0) + psign * pqty
        except Exception as _exc:
            _logger.debug("positions load skipped in pnl_attribution: %s", _exc)
            live_positions = None

    dyn_beta_pnl, used_dyn_beta, drift_symbols = _compute_dynamic_daily_beta_pnl(
        daily_qty_deltas=daily_qty_deltas,
        btc_r_series=btc_r_series,
        market_cache_dir=market_cache_dir,
        s_norm=s_norm,
        e_norm=e_norm,
        static_betas=betas,
        live_positions=live_positions,
    )
    if used_dyn_beta:
        directional_beta_raw = dyn_beta_pnl
        beta_method = "rolling_60d_causal_daily_path_pos_anchored" if live_positions is not None else "rolling_60d_causal_daily_path"
    else:
        directional_beta_raw = 0.0
        for sym, signed_n in by_sym_dir_sign.items():
            avg_exp = signed_n * 0.25
            directional_beta_raw += avg_exp * float(betas.get(sym, 1.0)) * btc_cum_ret
        beta_method = "window_static_fallback"

    _beta_capped = False
    if abs(realized_gross_usdt) > 1e-6:
        beta_cap = max(abs(realized_gross_usdt) * 1.25, 25.0)
        directional_beta_pnl = max(-beta_cap, min(beta_cap, directional_beta_raw))
        _beta_capped = abs(directional_beta_raw) > beta_cap + 1e-9
    else:
        directional_beta_pnl = 0.0
        _beta_capped = abs(directional_beta_raw) > 1e-6

    impl_shortfall_pnl = -slippage_is_cost_usdt
    cross_sectional_alpha_pnl = realized_gross_usdt - directional_beta_pnl - impl_shortfall_pnl

    f_beta = round(directional_beta_pnl, 4)
    f_alpha = round(cross_sectional_alpha_pnl, 4)
    f_fund = round(funding_carry_usdt, 4)
    f_fee = round(fee_drag_usdt, 4)
    f_is = round(impl_shortfall_pnl, 4)
    total_net = round(realized_gross_usdt + funding_carry_usdt + fee_drag_usdt, 4)
    sum_five = round(f_beta + f_alpha + f_fund + f_fee + f_is, 4)
    additivity_err = round(total_net - sum_five, 6)
    if abs(additivity_err) > 0.0:
        f_alpha = round(f_alpha + additivity_err, 4)
        sum_five = round(f_beta + f_alpha + f_fund + f_fee + f_is, 4)
        additivity_err = round(total_net - sum_five, 6)

    top_syms = sorted(
        (
            {"symbol": k, "realized_gross_pnl_usdt": round(v, 4), "notional_traded_usdt": round(by_sym_notional.get(k, 0.0), 2)}
            for k, v in by_sym_realized.items()
        ),
        key=lambda x: abs(x["realized_gross_pnl_usdt"]),
        reverse=True,
    )[:5]

    return {
        "window_start_utc": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "events_scanned": event_count,
        "total_net_pnl_usdt": total_net,
        "factors": {
            "directional_beta_pnl_usdt": f_beta,
            "cross_sectional_alpha_pnl_usdt": f_alpha,
            "funding_carry_pnl_usdt": f_fund,
            "fee_drag_pnl_usdt": f_fee,
            "implementation_shortfall_pnl_usdt": f_is,
        },
        "additivity_check_sum_usdt": sum_five,
        "additivity_error_usdt": additivity_err,
        "fee_breakdown": {
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "maker_ratio_pct": round((maker_fills / max(1, maker_fills + taker_fills)) * 100.0, 2) if (maker_fills + taker_fills) > 0 else 0.0,
            "maker_fee_usdt": round(maker_fee_usdt, 4),
            "taker_fee_usdt": round(taker_fee_usdt, 4),
        },
        "btc_period_return_pct": round(btc_cum_ret * 100.0, 3),
        "beta_method": beta_method,
        "directional_beta_raw_usdt": round(directional_beta_raw, 4),
        "beta_capped": _beta_capped,
        "inventory_drift_adjusted": bool(drift_symbols),
        "inventory_drift_symbols": drift_symbols,
        "per_symbol_top5": top_syms,
    }


def compute_five_factor_pnl_attribution(
    db_path: Path | str,
    market_cache_dir: Path | str | None = None,
    *,
    cutoff_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    if db_path is None or not str(db_path).strip():
        return {"ok": False, "reason": "db_missing"}
    dp = Path(str(db_path).strip())
    if not dp.is_file():
        return {"ok": False, "reason": "db_missing"}
    if isinstance(now_utc, datetime):
        now_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    else:
        now_dt = datetime.now(timezone.utc)
    if isinstance(cutoff_utc, str):
        eff_cutoff = _parse_utc(cutoff_utc) or datetime(2026, 12, 11, 15, 42, 0, tzinfo=timezone.utc)
    elif isinstance(cutoff_utc, datetime):
        eff_cutoff = cutoff_utc.astimezone(timezone.utc) if cutoff_utc.tzinfo else cutoff_utc.replace(tzinfo=timezone.utc)
    else:
        eff_cutoff = datetime(2026, 12, 11, 15, 42, 0, tzinfo=timezone.utc)
    mc = Path(market_cache_dir) if market_cache_dir is not None else (Path(__file__).resolve().parents[1] / "data_persistence" / "market_cache")
    from urllib.parse import quote
    norm_posix = dp.resolve().as_posix()
    prefix = "file:///" if (len(norm_posix) >= 2 and norm_posix[1] == ":") else "file:"
    ro_uri = f"{prefix}{quote(norm_posix, safe='/:_')}?mode=ro"
    try:
        conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(dp), timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=5000")
    except sqlite3.OperationalError as _bt_exc:
        _logger.debug("pnl_attribution busy_timeout skipped: %s", _bt_exc)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        cum = _compute_window_attribution(conn, tables, start_dt=eff_cutoff, end_dt=now_dt, market_cache_dir=mc)
        r24 = _compute_window_attribution(conn, tables, start_dt=now_dt - timedelta(hours=24), end_dt=now_dt, market_cache_dir=mc)
        return {
            "ok": True,
            "updated_at_utc": now_dt.isoformat(),
            "cumulative": cum,
            "rolling_24h": r24,
        }
    except Exception as exc:
        _logger.warning("compute_five_factor_pnl_attribution failed: %s", exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()
