from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    compute_rebalance_order,
)
from crypto_trading.leg3_shadow_observer import (
    SYMBOLS_12,
    compute_blend_bc_weights,
)
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from data_persistence.state_paths import resolve_local_state_dir, resolve_sqlite_path
from portfolio.regime_risk_allocator import (
    allocate_regime_sleeve_budgets,
    compute_market_regime_metrics,
    net_cross_sleeve_target_weights,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        if not math.isfinite(v):
            return None
        if abs(v) > 1e11:
            v /= 1000.0
        return datetime.fromtimestamp(v, tz=timezone.utc)
    s = str(raw).strip()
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
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _norm_sym(sym: Any) -> str:
    s = str(sym or "").strip().upper().split(":")[0]
    s = s.replace("/", "").replace("-", "")
    return s


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def load_live_telemetry(
    db_path: Path | str | None = None,
    heartbeat_path: Path | str | None = None,
    *,
    since_utc: str = "2026-12-23T00:00:00Z",
) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[1]
    local_dir = resolve_local_state_dir()
    if db_path is not None:
        eff_db = Path(db_path)
    else:
        env_db = os.getenv("STATE_DB_PATH", "").strip()
        local_db = local_dir / "system_state.db"
        if env_db and Path(env_db).is_file():
            eff_db = Path(env_db)
        elif local_db.is_file():
            eff_db = local_db
        else:
            eff_db = Path(
                resolve_sqlite_path("STATE_DB_PATH", "system_state.db", root_dir / "data_persistence" / "system_state.db")
            )
    eff_hb = Path(heartbeat_path) if heartbeat_path is not None else (local_dir / "crypto_bot_heartbeat.json")
    if not eff_hb.is_file():
        fb_hb = root_dir / "data_persistence" / "crypto_bot_heartbeat.json"
        if fb_hb.is_file():
            eff_hb = fb_hb

    since_dt = _parse_utc(since_utc) or datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
    since_ms = int(since_dt.timestamp() * 1000)
    since_date_prefix = since_dt.strftime("%Y-%m-%d")

    hb_data: dict[str, Any] = {}
    if eff_hb.is_file():
        try:
            raw = json.loads(eff_hb.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                hb_data = raw
        except Exception:
            hb_data = {}

    exec_q = hb_data.get("execution_quality") if isinstance(hb_data.get("execution_quality"), dict) else {}
    hb_summary = {
        "heartbeat_path": str(eff_hb),
        "updated_at_utc": hb_data.get("updated_at_utc"),
        "pid": hb_data.get("pid"),
        "cycle": int(hb_data.get("cycle") or 0),
        "trading_mode": str(hb_data.get("trading_mode") or ""),
        "initial_equity_usdt": _safe_float(hb_data.get("initial_equity_usdt"), 0.0),
        "total_equity_usdt": _safe_float(hb_data.get("total_equity_usdt"), 0.0),
        "pnl_usdt": _safe_float(hb_data.get("pnl_usdt"), 0.0),
        "pnl_pct": _safe_float(hb_data.get("pnl_pct"), 0.0),
        "execution_quality": {
            "maker_fills": int(exec_q.get("maker_fills") or 0),
            "taker_fills": int(exec_q.get("taker_fills") or 0),
            "maker_ratio_pct": _safe_float(exec_q.get("maker_ratio_pct"), 0.0),
            "cancels": int(exec_q.get("cancels") or 0),
            "replaces": int(exec_q.get("replaces") or 0),
            "adverse_pauses": int(exec_q.get("adverse_pauses") or 0),
            "mean_is_bps": _safe_float(exec_q.get("mean_is_bps"), 0.0),
        },
        "regime_allocation": hb_data.get("regime_allocation") if isinstance(hb_data.get("regime_allocation"), dict) else {},
        "active_symbols_count": len(hb_data.get("symbols") or []),
    }

    orders_list: list[dict[str, Any]] = []
    idem_list: list[dict[str, Any]] = []
    trade_logs_list: list[dict[str, Any]] = []
    income_list: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    if eff_db.is_file():
        conn = _connect_ro(eff_db)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

            if "orders" in tables:
                rows = conn.execute(
                    "SELECT id, exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp "
                    "FROM orders WHERE timestamp >= ? ORDER BY timestamp ASC",
                    (since_date_prefix,),
                ).fetchall()
                for r in rows:
                    dt = _parse_utc(r["timestamp"])
                    if dt is not None and dt >= since_dt:
                        d = dict(r)
                        d["dt_utc"] = dt.isoformat().replace("+00:00", "Z")
                        d["sym_norm"] = _norm_sym(r["symbol"])
                        orders_list.append(d)

            if "idempotent_orders" in tables:
                rows = conn.execute(
                    "SELECT client_order_id, exchange_order_id, symbol, side, order_type, amount, price, state, error_message, created_at, updated_at "
                    "FROM idempotent_orders WHERE created_at >= ? ORDER BY created_at ASC",
                    (since_date_prefix,),
                ).fetchall()
                for r in rows:
                    dt = _parse_utc(r["created_at"])
                    if dt is not None and dt >= since_dt:
                        d = dict(r)
                        d["dt_utc"] = dt.isoformat().replace("+00:00", "Z")
                        d["sym_norm"] = _norm_sym(r["symbol"])
                        idem_list.append(d)

            if "trade_logs" in tables:
                rows = conn.execute(
                    "SELECT id, symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp, exchange_order_id "
                    "FROM trade_logs WHERE timestamp >= ? ORDER BY timestamp ASC",
                    (since_date_prefix,),
                ).fetchall()
                for r in rows:
                    dt = _parse_utc(r["timestamp"])
                    if dt is not None and dt >= since_dt:
                        d = dict(r)
                        d["dt_utc"] = dt.isoformat().replace("+00:00", "Z")
                        d["sym_norm"] = _norm_sym(r["symbol"])
                        trade_logs_list.append(d)

            if "exchange_income_events" in tables:
                rows = conn.execute(
                    "SELECT event_key, tran_id, symbol, income_type, income, asset, event_time_ms "
                    "FROM exchange_income_events WHERE event_time_ms >= ? ORDER BY event_time_ms ASC",
                    (since_ms,),
                ).fetchall()
                for r in rows:
                    dt = _parse_utc(r["event_time_ms"])
                    d = dict(r)
                    d["dt_utc"] = dt.isoformat().replace("+00:00", "Z") if dt else ""
                    d["sym_norm"] = _norm_sym(r["symbol"])
                    income_list.append(d)

            if "account_equity" in tables:
                rows = conn.execute(
                    "SELECT total_equity, balance_usdt, unrealized_pnl, timestamp "
                    "FROM account_equity WHERE timestamp >= ? ORDER BY timestamp ASC",
                    (since_date_prefix,),
                ).fetchall()
                buckets: dict[str, dict[str, Any]] = {}
                for r in rows:
                    dt = _parse_utc(r["timestamp"])
                    if dt is None or dt < since_dt:
                        continue
                    hr_bar = (dt.hour // 4) * 4
                    b_dt = dt.replace(hour=hr_bar, minute=0, second=0, microsecond=0)
                    b_key = b_dt.isoformat().replace("+00:00", "Z")
                    eq_v = _safe_float(r["total_equity"], 0.0)
                    bal_v = _safe_float(r["balance_usdt"], 0.0)
                    unrl_v = _safe_float(r["unrealized_pnl"], 0.0)
                    if eq_v <= 0.0:
                        continue
                    entry = buckets.get(b_key)
                    if entry is None:
                        buckets[b_key] = {
                            "bar_open_utc": b_key,
                            "start_equity": eq_v,
                            "end_equity": eq_v,
                            "min_equity": eq_v,
                            "max_equity": eq_v,
                            "balance_usdt": bal_v,
                            "unrealized_pnl": unrl_v,
                            "samples": 1,
                        }
                    else:
                        entry["end_equity"] = eq_v
                        entry["min_equity"] = min(entry["min_equity"], eq_v)
                        entry["max_equity"] = max(entry["max_equity"], eq_v)
                        entry["balance_usdt"] = bal_v
                        entry["unrealized_pnl"] = unrl_v
                        entry["samples"] += 1
                equity_curve = [buckets[k] for k in sorted(buckets.keys())]
        finally:
            conn.close()

    filled_orders = [o for o in orders_list if str(o.get("status") or "").upper() in ("FILLED", "CLOSED", "PARTIALLY_FILLED")]
    rejected_orders = [o for o in orders_list if "REJECT" in str(o.get("status") or "").upper()]
    cancelled_idem = [i for i in idem_list if "CANCEL" in str(i.get("state") or "").upper()]
    rejected_idem = [i for i in idem_list if "REJECT" in str(i.get("state") or "").upper()]
    filled_idem = [i for i in idem_list if str(i.get("state") or "").upper() == "FILLED"]

    idem_req_by_oid = {
        str(i["exchange_order_id"]): _safe_float(i.get("price"), 0.0)
        for i in idem_list
        if i.get("exchange_order_id") and _safe_float(i.get("price"), 0.0) > 0.0
    }
    order_notional = 0.0
    order_fee = 0.0
    maker_orders = 0
    taker_orders = 0
    order_is_usdt = 0.0
    order_is_bps: list[float] = []
    for o in filled_orders:
        px = _safe_float(o.get("price"), 0.0)
        amt = _safe_float(o.get("amount"), 0.0)
        cost = _safe_float(o.get("cost"), px * amt)
        if cost <= 0.0:
            cost = max(0.0, px * amt)
        fee = abs(_safe_float(o.get("fee"), 0.0))
        order_notional += cost
        order_fee += fee
        bps = (fee / cost * 10000.0) if (cost > 0.0 and fee > 0.0) else -1.0
        otype = str(o.get("order_type") or "").upper()
        if (0.0 < bps < 3.5) or (bps <= 0.0 and otype == "LIMIT"):
            maker_orders += 1
        else:
            taker_orders += 1
        oid = str(o.get("exchange_order_id") or "")
        req_px = idem_req_by_oid.get(oid, 0.0)
        if req_px > 0.0 and px > 0.0:
            side = str(o.get("side") or "").upper()
            raw_bps = ((px - req_px) / req_px * 10000.0) if side == "BUY" else ((req_px - px) / req_px * 10000.0)
            if math.isfinite(raw_bps) and abs(raw_bps) <= 500.0:
                order_is_bps.append(raw_bps)
                order_is_usdt += cost * (raw_bps / 10000.0)

    inc_by_type: dict[str, float] = defaultdict(float)
    inc_cnt_by_type: dict[str, int] = defaultdict(int)
    for ev in income_list:
        it = str(ev.get("income_type") or "OTHER").upper()
        inc_by_type[it] += _safe_float(ev.get("income"), 0.0)
        inc_cnt_by_type[it] += 1

    closes = [t for t in trade_logs_list if str(t.get("action") or "").upper().startswith("CLOSE")]
    opens = [t for t in trade_logs_list if str(t.get("action") or "").upper().startswith("OPEN")]
    legacy_backfill_closes = [t for t in closes if "BACKFILL" in str(t.get("reason") or "").upper()]
    corrupt_zero_entry_closes = [
        t for t in closes
        if "BACKFILL" not in str(t.get("reason") or "").upper()
        and (_safe_float(t.get("price"), 0.0) * _safe_float(t.get("amount"), 0.0)) >= 50.0
        and abs(_safe_float(t.get("pnl"), 0.0)) >= 0.90 * (_safe_float(t.get("price"), 0.0) * _safe_float(t.get("amount"), 0.0))
    ]
    _corrupt_ids = {t.get("id") for t in corrupt_zero_entry_closes}
    live_exec_closes = [
        t for t in closes
        if "BACKFILL" not in str(t.get("reason") or "").upper()
        and t.get("id") not in _corrupt_ids
    ]
    win_closes = [t for t in closes if _safe_float(t.get("pnl"), 0.0) > 0.0]
    live_win_closes = [t for t in live_exec_closes if _safe_float(t.get("pnl"), 0.0) > 0.0]

    start_eq = equity_curve[0]["start_equity"] if equity_curve else (hb_summary["initial_equity_usdt"] or 4934.86)
    end_eq = equity_curve[-1]["end_equity"] if equity_curve else (hb_summary["total_equity_usdt"] or start_eq)
    live_max_dd_pct = 0.0
    if equity_curve:
        eq_vals = [float(b["end_equity"]) for b in equity_curve]
        peak = eq_vals[0]
        for v in eq_vals:
            peak = max(peak, v)
            if peak > 0.0:
                live_max_dd_pct = max(live_max_dd_pct, (peak - v) / peak * 100.0)

    return {
        "since_utc": since_dt.isoformat().replace("+00:00", "Z"),
        "db_path": str(eff_db),
        "heartbeat": hb_summary,
        "orders": orders_list,
        "idempotent_orders": idem_list,
        "trade_logs": trade_logs_list,
        "income_events": income_list,
        "equity_curve_4h": equity_curve,
        "summary": {
            "start_equity_usdt": round(start_eq, 4),
            "end_equity_usdt": round(end_eq, 4),
            "live_net_pnl_usdt": round(end_eq - start_eq, 4),
            "live_net_pnl_pct": round(((end_eq / start_eq) - 1.0) * 100.0, 4) if start_eq > 0 else 0.0,
            "live_max_dd_pct": round(live_max_dd_pct, 4),
            "orders_total": len(orders_list),
            "orders_filled": len(filled_orders),
            "orders_rejected": len(rejected_orders),
            "orders_filled_notional_usdt": round(order_notional, 4),
            "orders_fee_usdt": round(order_fee, 4),
            "orders_avg_fee_bps": round((order_fee / order_notional * 10000.0) if order_notional > 0 else 0.0, 4),
            "orders_maker_count": maker_orders,
            "orders_taker_count": taker_orders,
            "orders_maker_ratio_pct": round((maker_orders / max(1, maker_orders + taker_orders)) * 100.0, 2),
            "matched_order_is_usdt": round(order_is_usdt, 4),
            "matched_order_mean_is_bps": round(float(np.mean(order_is_bps)) if order_is_bps else 0.0, 4),
            "idem_total": len(idem_list),
            "idem_filled": len(filled_idem),
            "idem_cancelled": len(cancelled_idem),
            "idem_rejected": len(rejected_idem),
            "trade_logs_opens": len(opens),
            "trade_logs_closes": len(closes),
            "trade_logs_win_rate_pct": round(len(win_closes) / max(1, len(closes)) * 100.0, 2) if closes else 0.0,
            "legacy_backfill_closes_count": len(legacy_backfill_closes),
            "legacy_backfill_closes_pnl_usdt": round(sum(_safe_float(t.get("pnl"), 0.0) for t in legacy_backfill_closes), 4),
            "corrupt_zero_entry_closes_count": len(corrupt_zero_entry_closes),
            "corrupt_zero_entry_closes_pnl_usdt": round(sum(_safe_float(t.get("pnl"), 0.0) for t in corrupt_zero_entry_closes), 4),
            "live_exec_closes_count": len(live_exec_closes),
            "live_exec_win_rate_pct": round(len(live_win_closes) / max(1, len(live_exec_closes)) * 100.0, 2) if live_exec_closes else 0.0,
            "live_exec_closes_pnl_usdt": round(sum(_safe_float(t.get("pnl"), 0.0) for t in live_exec_closes), 4),
            "income_realized_pnl_usdt": round(inc_by_type.get("REALIZED_PNL", 0.0), 4),
            "income_commission_usdt": round(inc_by_type.get("COMMISSION", 0.0), 4),
            "income_funding_fee_usdt": round(inc_by_type.get("FUNDING_FEE", 0.0), 4),
            "income_events_counts": dict(inc_cnt_by_type),
        },
    }


def _load_4h_and_funding_panel(
    market_cache_dir: Path,
    symbols: Sequence[str] = SYMBOLS_12,
) -> dict[str, Any]:
    ohlcv: dict[str, pd.DataFrame] = {}
    fund_raw: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        cands = sorted(market_cache_dir.glob(f"{sym}_4h_*.csv"), key=lambda x: x.stat().st_size, reverse=True)
        if not cands:
            cands = sorted(market_cache_dir.glob(f"{sym}_4h.csv"))
        if not cands:
            continue
        from crypto_trading.market_data_store import load_ohlcv_cached as _mds_load_cached
        df = _mds_load_cached(cands[0], ttl_sec=30.0).copy()
        if df.empty or "OpenTime" not in df.columns:
            continue
        ot_ser = pd.to_numeric(df["OpenTime"], errors="coerce")
        df = df.loc[ot_ser.notna()].copy()
        if df.empty:
            continue
        ot_vals = ot_ser.loc[ot_ser.notna()].astype("int64")
        if len(ot_vals) > 0 and float(ot_vals.abs().median()) < 1e11:
            ot_vals = ot_vals * 1000
        df["OpenTime"] = ot_vals
        df = df.drop_duplicates(subset=["OpenTime"], keep="last").sort_values("OpenTime").reset_index(drop=True)
        df.index = pd.DatetimeIndex(pd.to_datetime(df["OpenTime"], unit="ms", utc=True))
        for col in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        ohlcv[sym] = df

        fund_candidates = [
            market_cache_dir / f"{sym}_funding_500.csv",
            market_cache_dir / f"{sym}_funding_full.csv",
            market_cache_dir / f"{sym}_funding_hist.csv",
        ]
        fund_frames: list[pd.DataFrame] = []
        for fp in fund_candidates:
            if not fp.is_file():
                continue
            fdf = pd.read_csv(fp)
            if not fdf.empty and "fundingTime" in fdf.columns and "fundingRate" in fdf.columns:
                fdf = fdf[["fundingTime", "fundingRate"]].copy()
                ft_ser = pd.to_numeric(fdf["fundingTime"], errors="coerce")
                fdf = fdf.loc[ft_ser.notna()].copy()
                if fdf.empty:
                    continue
                ft_vals = ft_ser.loc[ft_ser.notna()].astype("int64")
                if len(ft_vals) > 0 and float(ft_vals.abs().median()) < 1e11:
                    ft_vals = ft_vals * 1000
                fdf["fundingTime"] = ft_vals
                fdf["fundingRate"] = pd.to_numeric(fdf["fundingRate"], errors="coerce").fillna(0.0)
                fund_frames.append(fdf)
        if fund_frames:
            fdf_all = pd.concat(fund_frames, ignore_index=True)
            fdf_all = fdf_all.drop_duplicates(subset=["fundingTime"], keep="last").sort_values("fundingTime").reset_index(drop=True)
            fund_raw[sym] = fdf_all

    avail_syms = [s for s in symbols if s in ohlcv]
    if not avail_syms:
        return {"symbols": [], "index": pd.DatetimeIndex([], tz="UTC")}

    common_idx = ohlcv[avail_syms[0]].index
    for s in avail_syms[1:]:
        common_idx = common_idx.intersection(ohlcv[s].index)
    common_idx = common_idx.sort_values()

    close_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Close"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    high_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "High"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    low_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Low"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    open_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Open"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)

    open_ms = common_idx.as_unit("ms").asi8.astype("int64")
    close_ms = open_ms + 14_400_000
    fund_bar_sum = pd.DataFrame(0.0, index=common_idx, columns=avail_syms)
    fund_last = pd.DataFrame(0.0, index=common_idx, columns=avail_syms)
    for s in avail_syms:
        if s not in fund_raw or fund_raw[s].empty:
            continue
        ft = fund_raw[s]["fundingTime"].to_numpy(dtype="int64")
        fr = fund_raw[s]["fundingRate"].to_numpy(dtype=float)
        pos = np.searchsorted(close_ms, ft, side="right")
        valid = (ft >= open_ms[0]) & (pos < len(common_idx))
        bar_sums = np.zeros(len(common_idx), dtype=float)
        np.add.at(bar_sums, pos[valid], fr[valid])
        last_idx = np.searchsorted(ft, close_ms, side="right") - 1
        last_vals = np.where(last_idx >= 0, fr[np.clip(last_idx, 0, len(fr) - 1)], 0.0)
        max_ft = int(ft[-1])
        for b_i in range(len(common_idx)):
            if open_ms[b_i] > max_ft and common_idx[b_i].hour in (0, 8, 16):
                bar_sums[b_i] = float(last_vals[b_i])
        fund_bar_sum[s] = bar_sums
        fund_last[s] = last_vals

    return {
        "symbols": avail_syms,
        "index": common_idx,
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "ret": close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0),
        "funding_bar_sum": fund_bar_sum,
        "funding_last": fund_last,
        "ohlcv": ohlcv,
    }


def _simulate_3sleeve_window(
    *,
    panel: dict[str, Any],
    raw_targets: np.ndarray,
    atr_pct_mat: np.ndarray,
    start_bar: int,
    end_bar: int,
    initial_equity_usdt: float,
    deadband: float,
    min_rebalance_notional_usdt: float,
    fee_one_way_bps: float,
    slippage_one_way_bps: float,
    use_real_funding: bool,
    assumed_funding_8h_bps: float = 1.0,
    signal_lag_bars: int = 1,
) -> dict[str, Any]:
    syms = panel["symbols"]
    close_mat = panel["close"][syms].to_numpy(dtype=float)
    ret_mat = panel["ret"][syms].to_numpy(dtype=float)
    fund_mat = panel["funding_bar_sum"][syms].to_numpy(dtype=float)
    idx = panel["index"]
    n_syms = len(syms)
    cur_w = np.zeros(n_syms, dtype=float)
    entry_px = np.zeros(n_syms, dtype=float)
    eq = float(initial_equity_usdt)
    gross_pnl_tot = 0.0
    fee_tot = 0.0
    slip_tot = 0.0
    fund_tot = 0.0
    turnover_notional = 0.0
    rebal_cnt = 0
    deadband_hold_cnt = 0
    min_notional_hold_cnt = 0
    bar_records: list[dict[str, Any]] = []

    cfg = ContinuousRebalanceConfig(
        deadband=float(deadband),
        min_rebalance_notional_usdt=float(min_rebalance_notional_usdt),
        emergency_atr_mult=4.5,
        soft_unwind_atr_mult=2.8,
        soft_unwind_cut_fraction=0.50,
    )

    for i in range(start_bar, end_bar + 1):
        sig_idx = max(0, i - max(0, int(signal_lag_bars)))
        bar_gross = 0.0
        bar_fund = 0.0
        for j in range(n_syms):
            w_prev = cur_w[j]
            if abs(w_prev) > 1e-9:
                r_j = _safe_float(ret_mat[i, j], 0.0)
                bar_gross += eq * w_prev * r_j
                if use_real_funding:
                    f_j = _safe_float(fund_mat[i, j], 0.0)
                    bar_fund += eq * (-w_prev * f_j)
                else:
                    if idx[i].hour in (0, 8, 16):
                        bar_fund += eq * (-w_prev * (assumed_funding_8h_bps / 10000.0))

        eq_after_mkt = max(1.0, eq + bar_gross + bar_fund)
        bar_fee = 0.0
        bar_slip = 0.0
        for j in range(n_syms):
            px = close_mat[i, j]
            tgt_w = float(raw_targets[sig_idx, j])
            unrl_loss = 0.0
            if abs(cur_w[j]) > 1e-6 and entry_px[j] > 0.0 and px > 0.0:
                unrl_loss = ((entry_px[j] - px) / entry_px[j]) if cur_w[j] > 0.0 else ((px - entry_px[j]) / entry_px[j])
            dec = compute_rebalance_order(
                current_weight=cur_w[j],
                target_weight=tgt_w,
                equity_usdt=eq_after_mkt,
                mark_price=px,
                atr_pct=float(atr_pct_mat[sig_idx, j]),
                unrealized_loss_pct=unrl_loss,
                config=cfg,
            )
            act = str(dec["action"])
            if act == "HOLD":
                rsn = str(dec.get("reason") or "")
                if "DEADBAND" in rsn:
                    deadband_hold_cnt += 1
                elif "MIN_NOTIONAL" in rsn:
                    min_notional_hold_cnt += 1
                continue
            new_w = float(dec["target_weight"])
            dw = abs(new_w - cur_w[j])
            if dw > 1e-9:
                notional = dw * eq_after_mkt
                turnover_notional += notional
                is_emg = act == "EMERGENCY_EXIT"
                f_bps = 5.0 if is_emg else float(fee_one_way_bps)
                s_bps = 2.0 if is_emg else float(slippage_one_way_bps)
                bar_fee += notional * (f_bps / 10000.0)
                bar_slip += notional * (s_bps / 10000.0)
                rebal_cnt += 1
                if cur_w[j] * new_w < 0.0 or (abs(cur_w[j]) < 1e-6 and abs(new_w) >= 1e-6):
                    entry_px[j] = px
                elif abs(new_w) < 1e-6:
                    entry_px[j] = 0.0
                cur_w[j] = new_w

        eq = max(1.0, eq_after_mkt - bar_fee - bar_slip)
        gross_pnl_tot += bar_gross
        fund_tot += bar_fund
        fee_tot += bar_fee
        slip_tot += bar_slip
        bar_records.append({
            "bar_open_utc": idx[i].isoformat().replace("+00:00", "Z"),
            "equity_usdt": round(eq, 4),
            "bar_gross_usdt": round(bar_gross, 4),
            "bar_fund_usdt": round(bar_fund, 4),
            "bar_cost_usdt": round(bar_fee + bar_slip, 4),
            "gross_leverage": round(float(np.sum(np.abs(cur_w))), 4),
        })

    net_pnl = eq - float(initial_equity_usdt)
    return {
        "initial_equity_usdt": round(float(initial_equity_usdt), 4),
        "final_equity_usdt": round(eq, 4),
        "net_pnl_usdt": round(net_pnl, 4),
        "net_pnl_bps": round((net_pnl / initial_equity_usdt) * 10000.0, 2) if initial_equity_usdt > 0 else 0.0,
        "gross_pnl_usdt": round(gross_pnl_tot, 4),
        "funding_pnl_usdt": round(fund_tot, 4),
        "fee_usdt": round(-fee_tot, 4),
        "slippage_usdt": round(-slip_tot, 4),
        "turnover_notional_usdt": round(turnover_notional, 4),
        "rebalance_count": int(rebal_cnt),
        "deadband_hold_count": int(deadband_hold_cnt),
        "min_notional_hold_count": int(min_notional_hold_cnt),
        "bar_curve": bar_records,
    }


def run_causal_offline_replay(
    market_cache_dir: Path | str | None = None,
    *,
    start_utc: str = "2026-12-23T00:00:00Z",
    end_utc: str | None = None,
    initial_equity_usdt: float = 4934.86,
) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[1]
    mc_dir = Path(market_cache_dir) if market_cache_dir is not None else (root_dir / "data_persistence" / "market_cache")
    panel = _load_4h_and_funding_panel(mc_dir, SYMBOLS_12)
    syms = panel.get("symbols") or []
    idx = panel.get("index")
    if not syms or idx is None or len(idx) < 50:
        return {"ok": False, "error": "INSUFFICIENT_4H_CACHE", "bars_aligned": 0}

    start_dt = _parse_utc(start_utc) or datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
    end_dt = _parse_utc(end_utc) if end_utc else idx[-1].to_pydatetime()
    ts_arr = idx.to_pydatetime()
    in_win = [k for k, dt in enumerate(ts_arr) if dt >= start_dt and dt <= end_dt]
    if not in_win:
        start_bar = max(1, len(idx) - 24)
        end_bar = len(idx) - 1
    else:
        start_bar = max(1, in_win[0])
        end_bar = in_win[-1]

    warmup_start = max(0, start_bar - 450)
    close_df = panel["close"].iloc[warmup_start : end_bar + 1].copy()
    high_df = panel["high"].iloc[warmup_start : end_bar + 1].copy()
    low_df = panel["low"].iloc[warmup_start : end_bar + 1].copy()
    ret_df = panel["ret"].iloc[warmup_start : end_bar + 1].copy()
    sub_idx = close_df.index
    n_sub = len(sub_idx)
    n_syms = len(syms)

    atr_pct_mat = np.full((n_sub, n_syms), 0.02, dtype=float)
    for j, s in enumerate(syms):
        c_s = close_df[s]
        h_s = high_df[s]
        l_s = low_df[s]
        pc = c_s.shift(1)
        tr = pd.concat([(h_s - l_s).abs(), (h_s - pc).abs(), (l_s - pc).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
        atr_pct_mat[:, j] = (atr / c_s.replace(0.0, np.nan)).fillna(0.02).to_numpy(dtype=float)

    sleeve_a_syms = [s for s in ("ETHUSDT", "SUIUSDT", "LINKUSDT") if s in syms]
    sa_raw = {s: np.zeros(n_sub, dtype=float) for s in sleeve_a_syms}
    for s in sleeve_a_syms:
        df_s = panel["ohlcv"][s].loc[sub_idx].copy()
        st_a = VolTargetTSMOMStrategy(
            timeframe="4h",
            lookback_bars=240,
            vol_window_bars=90,
            target_ann_vol=0.25,
            vol_estimator="yz",
            decouple_vol_sizing=True,
        )
        sig_a = st_a.generate_signals(df_s)
        sa_raw[s] = pd.to_numeric(sig_a.get("raw_signal", sig_a.get("signal", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    sb_raw = np.zeros(n_sub, dtype=float)
    if "XRPUSDT" in syms:
        df_xrp = panel["ohlcv"]["XRPUSDT"].loc[sub_idx].copy()
        df_xrp["FUNDING_RATE"] = panel["funding_last"]["XRPUSDT"].loc[sub_idx].to_numpy(dtype=float)
        df_btc = panel["ohlcv"]["BTCUSDT"].loc[sub_idx].copy() if "BTCUSDT" in syms else None
        st_b = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=True, stateful_hold=True)
        sig_b = st_b.generate_signals(df_xrp, btc_df=df_btc)
        sb_raw = pd.to_numeric(sig_b.get("raw_signal", sig_b.get("signal", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    daily_close = close_df.resample("1D", closed="left", label="left").last().dropna(how="all")
    bc_1d = compute_blend_bc_weights(daily_close)
    bc_1d_lag = bc_1d.shift(1).fillna(0.0)
    bc_4h = bc_1d_lag.reindex(sub_idx, method="ffill").fillna(0.0)

    raw_targets = np.zeros((n_sub, n_syms), dtype=float)
    rel_start = start_bar - warmup_start
    rel_end = end_bar - warmup_start

    for k in range(max(30, rel_start - 2), rel_end + 1):
        d_hist = daily_close.loc[daily_close.index <= sub_idx[k].normalize()]
        if len(d_hist) > 2:
            d_hist = d_hist.iloc[:-1]
        reg_m = compute_market_regime_metrics(d_hist) if len(d_hist) >= 25 else {"regime": "CHOP_RANGE", "vol_target_scalar": 0.9}
        budgets = allocate_regime_sleeve_budgets(reg_m, enable_sleeve_c=True)["budgets"]
        sa_map = {s: float(sa_raw[s][k]) for s in sleeve_a_syms}
        sb_map = {"XRPUSDT": float(sb_raw[k])} if "XRPUSDT" in syms else {}
        sc_map = {s: float(bc_4h.iloc[k].get(s, 0.0)) for s in syms if s in bc_4h.columns}
        r_win = ret_df.iloc[max(0, k - 120) : k + 1]
        netted = net_cross_sleeve_target_weights(
            {"sleeve_a_trend": sa_map, "sleeve_b_squeeze": sb_map, "sleeve_c_neutral": sc_map},
            budgets,
            target_portfolio_vol=0.32 * float(reg_m.get("vol_target_scalar", 1.0)),
            returns_df=r_win,
            bars_per_year=2190.0,
            max_gross_leverage=1.50,
        )
        nw = netted.get("net_weights") or {}
        for j, s in enumerate(syms):
            raw_targets[k, j] = float(nw.get(s, 0.0))

    sub_panel = {
        "symbols": syms,
        "index": sub_idx,
        "close": close_df,
        "ret": ret_df,
        "funding_bar_sum": panel["funding_bar_sum"].loc[sub_idx],
    }

    ideal_zero_latency = _simulate_3sleeve_window(
        panel=sub_panel,
        raw_targets=raw_targets,
        atr_pct_mat=atr_pct_mat,
        start_bar=rel_start,
        end_bar=rel_end,
        initial_equity_usdt=initial_equity_usdt,
        deadband=0.0,
        min_rebalance_notional_usdt=0.0,
        fee_one_way_bps=2.0,
        slippage_one_way_bps=0.5,
        use_real_funding=False,
        assumed_funding_8h_bps=1.0,
        signal_lag_bars=1,
    )
    with_deadband = _simulate_3sleeve_window(
        panel=sub_panel,
        raw_targets=raw_targets,
        atr_pct_mat=atr_pct_mat,
        start_bar=rel_start,
        end_bar=rel_end,
        initial_equity_usdt=initial_equity_usdt,
        deadband=0.05,
        min_rebalance_notional_usdt=25.0,
        fee_one_way_bps=2.0,
        slippage_one_way_bps=0.5,
        use_real_funding=False,
        assumed_funding_8h_bps=1.0,
        signal_lag_bars=1,
    )
    with_real_funding = _simulate_3sleeve_window(
        panel=sub_panel,
        raw_targets=raw_targets,
        atr_pct_mat=atr_pct_mat,
        start_bar=rel_start,
        end_bar=rel_end,
        initial_equity_usdt=initial_equity_usdt,
        deadband=0.05,
        min_rebalance_notional_usdt=25.0,
        fee_one_way_bps=2.0,
        slippage_one_way_bps=0.5,
        use_real_funding=True,
        signal_lag_bars=1,
    )
    with_extra_bar_lag = _simulate_3sleeve_window(
        panel=sub_panel,
        raw_targets=raw_targets,
        atr_pct_mat=atr_pct_mat,
        start_bar=rel_start,
        end_bar=rel_end,
        initial_equity_usdt=initial_equity_usdt,
        deadband=0.05,
        min_rebalance_notional_usdt=25.0,
        fee_one_way_bps=2.0,
        slippage_one_way_bps=0.5,
        use_real_funding=True,
        signal_lag_bars=2,
    )

    return {
        "ok": True,
        "window_start_utc": sub_idx[rel_start].isoformat().replace("+00:00", "Z"),
        "window_end_utc": sub_idx[rel_end].isoformat().replace("+00:00", "Z"),
        "bars_replayed": int(rel_end - rel_start + 1),
        "symbols_count": len(syms),
        "ideal_frictionless_model": ideal_zero_latency,
        "deadband_and_min_notional_model": with_deadband,
        "real_funding_model": with_real_funding,
        "extra_1bar_latency_model": with_extra_bar_lag,
        "close_panel": close_df.iloc[rel_start : rel_end + 1],
    }


def decompose_live_vs_replay_drift(
    live: dict[str, Any],
    replay: dict[str, Any],
) -> dict[str, Any]:
    live_sum = live.get("summary") or {}
    start_eq = max(1.0, _safe_float(live_sum.get("start_equity_usdt"), 4934.86))
    end_eq = _safe_float(live_sum.get("end_equity_usdt"), start_eq)
    live_pnl = end_eq - start_eq
    live_notional = max(1.0, _safe_float(live_sum.get("orders_filled_notional_usdt"), 1.0))

    ideal = replay.get("ideal_frictionless_model") or {}
    db_mod = replay.get("deadband_and_min_notional_model") or {}
    rf_mod = replay.get("real_funding_model") or {}
    lag_mod = replay.get("extra_1bar_latency_model") or {}
    close_panel: pd.DataFrame | None = replay.get("close_panel")

    win_end_dt = _parse_utc(replay.get("window_end_utc"))
    eq_curve_live = live.get("equity_curve_4h") or []
    overlap_eq = [
        b for b in eq_curve_live
        if (_parse_utc(b.get("bar_open_utc")) is not None and (win_end_dt is None or _parse_utc(b.get("bar_open_utc")) <= win_end_dt))
    ]
    live_overlap_end_eq = _safe_float(overlap_eq[-1]["end_equity"], end_eq) if overlap_eq else end_eq
    live_overlap_pnl = live_overlap_end_eq - start_eq
    post_cache_tail_pnl = end_eq - live_overlap_end_eq

    fill_delay_usdt = 0.0
    fill_delay_samples = 0
    if isinstance(close_panel, pd.DataFrame) and not close_panel.empty:
        col_map = {str(c).upper(): c for c in close_panel.columns}
        panel_ms = close_panel.index.as_unit("ms").asi8
        for o in live.get("orders") or []:
            if str(o.get("status") or "").upper() not in ("FILLED", "CLOSED", "PARTIALLY_FILLED"):
                continue
            dt = _parse_utc(o.get("dt_utc") or o.get("timestamp"))
            if dt is None or (win_end_dt is not None and dt > win_end_dt):
                continue
            sym = str(o.get("sym_norm") or _norm_sym(o.get("symbol")))
            if sym not in col_map:
                continue
            bar_dt = dt.replace(hour=(dt.hour // 4) * 4, minute=0, second=0, microsecond=0)
            bar_ms = int(bar_dt.timestamp() * 1000)
            pos = int(np.searchsorted(panel_ms, bar_ms, side="right")) - 1
            if pos < 0:
                continue
            ref_px = _safe_float(close_panel.iloc[pos][col_map[sym]], 0.0)
            fill_px = _safe_float(o.get("price"), 0.0)
            amt = _safe_float(o.get("amount"), 0.0)
            side = str(o.get("side") or "").upper()
            if ref_px > 0.0 and fill_px > 0.0 and amt > 0.0:
                sgn = 1.0 if side == "BUY" else -1.0
                fill_delay_usdt += sgn * (ref_px - fill_px) * amt
                fill_delay_samples += 1

    latency_sensitivity_usdt = _safe_float(lag_mod.get("gross_pnl_usdt"), 0.0) - _safe_float(rf_mod.get("gross_pnl_usdt"), 0.0)
    signal_latency_drift_usdt = fill_delay_usdt + 0.25 * latency_sensitivity_usdt

    deadband_drift_usdt = _safe_float(db_mod.get("net_pnl_usdt"), 0.0) - _safe_float(ideal.get("net_pnl_usdt"), 0.0)

    cancelled_idem = [
        i for i in (live.get("idempotent_orders") or [])
        if any(tok in str(i.get("state") or "").upper() for tok in ("CANCEL", "REJECT"))
    ]
    filled_by_sym: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    for o in live.get("orders") or []:
        if str(o.get("status") or "").upper() in ("FILLED", "CLOSED", "PARTIALLY_FILLED"):
            dt = _parse_utc(o.get("dt_utc") or o.get("timestamp"))
            px = _safe_float(o.get("price"), 0.0)
            if dt is not None and px > 0.0:
                filled_by_sym[str(o.get("sym_norm") or _norm_sym(o.get("symbol")))].append((dt, px))

    missed_favorable_usdt = 0.0
    saved_adverse_usdt = 0.0
    queue_miss_matched = 0
    unique_cancel_chains: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ci in cancelled_idem:
        dt = _parse_utc(ci.get("dt_utc") or ci.get("created_at"))
        sym = str(ci.get("sym_norm") or _norm_sym(ci.get("symbol")))
        req_px = _safe_float(ci.get("price"), 0.0)
        amt = _safe_float(ci.get("amount"), 0.0)
        side = str(ci.get("side") or "").upper()
        if dt is None or req_px <= 0.0 or amt <= 0.0:
            continue
        bar_dt = dt.replace(hour=(dt.hour // 4) * 4, minute=0, second=0, microsecond=0)
        chain_key = (sym, side, bar_dt.isoformat())
        if chain_key not in unique_cancel_chains:
            unique_cancel_chains[chain_key] = {
                "first_dt": dt,
                "last_dt": dt,
                "sym": sym,
                "side": side,
                "first_req_px": req_px,
                "max_amt": amt,
                "attempts": 1,
            }
        else:
            ch = unique_cancel_chains[chain_key]
            if dt < ch["first_dt"]:
                ch["first_dt"] = dt
                ch["first_req_px"] = req_px
            ch["last_dt"] = max(ch["last_dt"], dt)
            ch["max_amt"] = max(ch["max_amt"], amt)
            ch["attempts"] += 1

    for _flist in filled_by_sym.values():
        _flist.sort(key=lambda pair: pair[0])

    panel_ms_q = close_panel.index.as_unit("ms").asi8 if (isinstance(close_panel, pd.DataFrame) and not close_panel.empty) else np.array([], dtype="int64")
    for ch in unique_cancel_chains.values():
        dt = ch["first_dt"]
        last_dt = ch["last_dt"]
        sym = ch["sym"]
        req_px = ch["first_req_px"]
        amt = ch["max_amt"]
        side = ch["side"]
        next_px = 0.0
        for fdt, fpx in filled_by_sym.get(sym, []):
            sec_diff = (fdt - last_dt).total_seconds()
            if 0.0 < sec_diff <= 14400.0:
                next_px = fpx
                break
        if next_px <= 0.0 and len(panel_ms_q) > 0 and sym in close_panel.columns:
            dt_ms = int(dt.timestamp() * 1000)
            nxt_idx = int(np.searchsorted(panel_ms_q, dt_ms, side="right"))
            if nxt_idx < len(panel_ms_q):
                next_px = _safe_float(close_panel.iloc[nxt_idx][sym], 0.0)
        if next_px > 0.0:
            sgn = 1.0 if side == "BUY" else -1.0
            opp = sgn * (req_px - next_px) * amt
            if opp < 0.0:
                missed_favorable_usdt += opp
            else:
                saved_adverse_usdt += opp
            queue_miss_matched += 1

    maker_queue_miss_usdt = missed_favorable_usdt + saved_adverse_usdt

    live_commission = _safe_float(live_sum.get("income_commission_usdt"), 0.0)
    if live_commission == 0.0:
        live_commission = -_safe_float(live_sum.get("orders_fee_usdt"), 0.0)
    live_is_usdt = -_safe_float(live_sum.get("matched_order_is_usdt"), 0.0)
    modeled_fee_slip = _safe_float(db_mod.get("fee_usdt"), 0.0) + _safe_float(db_mod.get("slippage_usdt"), 0.0)
    fee_slip_drift_usdt = (live_commission + live_is_usdt) - modeled_fee_slip

    live_funding = _safe_float(live_sum.get("income_funding_fee_usdt"), 0.0)
    modeled_funding = _safe_float(db_mod.get("funding_pnl_usdt"), 0.0)
    funding_drift_usdt = live_funding - modeled_funding

    def _bps_eq(val: float) -> float:
        return round((val / start_eq) * 10000.0, 2) if start_eq > 0.0 else 0.0

    def _bps_notional(val: float) -> float:
        return round((val / live_notional) * 10000.0, 2) if live_notional > 0.0 else 0.0

    legacy_pnl = _safe_float(live_sum.get("legacy_backfill_closes_pnl_usdt"), 0.0)
    total_live_minus_ideal_usdt = live_overlap_pnl - _safe_float(ideal.get("net_pnl_usdt"), 0.0)
    sum_5_factors = (
        signal_latency_drift_usdt
        + deadband_drift_usdt
        + maker_queue_miss_usdt
        + fee_slip_drift_usdt
        + funding_drift_usdt
    )
    residual_regime_legacy_usdt = total_live_minus_ideal_usdt - sum_5_factors

    replay_by_bar = {b["bar_open_utc"]: b["equity_usdt"] for b in (rf_mod.get("bar_curve") or [])}
    eq_align: list[dict[str, Any]] = []
    for lb in overlap_eq:
        ts = lb["bar_open_utc"]
        rep_eq = replay_by_bar.get(ts)
        eq_align.append({
            "bar_open_utc": ts,
            "live_equity_usdt": round(_safe_float(lb.get("end_equity"), 0.0), 2),
            "replay_equity_usdt": round(_safe_float(rep_eq, 0.0), 2) if rep_eq is not None else None,
            "gap_usdt": round(_safe_float(lb.get("end_equity"), 0.0) - _safe_float(rep_eq, 0.0), 2) if rep_eq is not None else None,
        })

    hb_eq_q = (live.get("heartbeat") or {}).get("execution_quality") or {}
    adverse_pauses = int(hb_eq_q.get("adverse_pauses") or 0)
    cancels_cnt = int(hb_eq_q.get("cancels") or 0)
    replaces_cnt = int(hb_eq_q.get("replaces") or 0)
    taker_saved_usdt = live_notional * ((5.0 - _safe_float(live_sum.get("orders_avg_fee_bps"), 2.0)) / 10000.0)

    return {
        "equity_reconciliation": {
            "start_equity_usdt": round(start_eq, 2),
            "live_overlap_end_equity_usdt": round(live_overlap_end_eq, 2),
            "live_latest_end_equity_usdt": round(end_eq, 2),
            "live_overlap_pnl_usdt": round(live_overlap_pnl, 4),
            "live_overlap_pnl_bps": _bps_eq(live_overlap_pnl),
            "live_full_pnl_usdt": round(live_pnl, 4),
            "post_cache_tail_pnl_usdt": round(post_cache_tail_pnl, 4),
            "offline_ideal_pnl_usdt": _safe_float(ideal.get("net_pnl_usdt"), 0.0),
            "offline_ideal_pnl_bps": _bps_eq(_safe_float(ideal.get("net_pnl_usdt"), 0.0)),
            "offline_real_funding_pnl_usdt": _safe_float(rf_mod.get("net_pnl_usdt"), 0.0),
            "total_live_minus_ideal_drift_usdt": round(total_live_minus_ideal_usdt, 4),
            "total_live_minus_ideal_drift_bps": _bps_eq(total_live_minus_ideal_usdt),
            "five_factor_explained_usdt": round(sum_5_factors, 4),
            "five_factor_explained_bps": _bps_eq(sum_5_factors),
            "legacy_backfill_pnl_usdt": round(legacy_pnl, 4),
            "residual_position_and_legacy_drift_usdt": round(residual_regime_legacy_usdt, 4),
            "residual_position_and_legacy_drift_bps": _bps_eq(residual_regime_legacy_usdt),
        },
        "five_drift_components": {
            "signal_latency_drift": {
                "usdt": round(signal_latency_drift_usdt, 4),
                "bps_of_equity": _bps_eq(signal_latency_drift_usdt),
                "bps_of_notional": _bps_notional(signal_latency_drift_usdt),
                "fill_vs_bar_close_usdt": round(fill_delay_usdt, 4),
                "extra_bar_lag_sensitivity_usdt": round(latency_sensitivity_usdt, 4),
                "fills_evaluated": int(fill_delay_samples),
            },
            "deadband_and_min_notional_drift": {
                "usdt": round(deadband_drift_usdt, 4),
                "bps_of_equity": _bps_eq(deadband_drift_usdt),
                "bps_of_notional": _bps_notional(deadband_drift_usdt),
                "deadband_holds": int(db_mod.get("deadband_hold_count") or 0),
                "min_notional_holds": int(db_mod.get("min_notional_hold_count") or 0),
                "turnover_saved_usdt": round(
                    _safe_float(ideal.get("turnover_notional_usdt"), 0.0) - _safe_float(db_mod.get("turnover_notional_usdt"), 0.0),
                    2,
                ),
            },
            "maker_queue_miss_opportunity_cost": {
                "usdt": round(maker_queue_miss_usdt, 4),
                "bps_of_equity": _bps_eq(maker_queue_miss_usdt),
                "bps_of_notional": _bps_notional(maker_queue_miss_usdt),
                "missed_favorable_fill_usdt": round(missed_favorable_usdt, 4),
                "saved_adverse_selection_usdt": round(saved_adverse_usdt, 4),
                "cancelled_or_rejected_orders": len(cancelled_idem),
                "unique_cancel_replace_chains": len(unique_cancel_chains),
                "matched_counterfactuals": int(queue_miss_matched),
            },
            "fee_and_slippage_drift": {
                "usdt": round(fee_slip_drift_usdt, 4),
                "bps_of_equity": _bps_eq(fee_slip_drift_usdt),
                "bps_of_notional": _bps_notional(fee_slip_drift_usdt),
                "live_commission_usdt": round(live_commission, 4),
                "live_implementation_shortfall_usdt": round(live_is_usdt, 4),
                "modeled_fee_and_slip_usdt": round(modeled_fee_slip, 4),
                "live_avg_fee_bps": _safe_float(live_sum.get("orders_avg_fee_bps"), 2.0),
                "maker_fee_savings_vs_taker_usdt": round(taker_saved_usdt, 4),
            },
            "funding_settlement_drift": {
                "usdt": round(funding_drift_usdt, 4),
                "bps_of_equity": _bps_eq(funding_drift_usdt),
                "bps_of_notional": _bps_notional(funding_drift_usdt),
                "live_funding_fee_usdt": round(live_funding, 4),
                "modeled_funding_usdt": round(modeled_funding, 4),
                "real_hist_funding_replay_usdt": round(_safe_float(rf_mod.get("funding_pnl_usdt"), 0.0), 4),
            },
        },
        "execution_diagnostics": {
            "maker_ratio_pct": _safe_float(live_sum.get("orders_maker_ratio_pct"), 100.0),
            "heartbeat_maker_fills": int(hb_eq_q.get("maker_fills") or 0),
            "heartbeat_taker_fills": int(hb_eq_q.get("taker_fills") or 0),
            "heartbeat_cancels": cancels_cnt,
            "heartbeat_replaces": replaces_cnt,
            "heartbeat_adverse_pauses": adverse_pauses,
            "heartbeat_mean_is_bps": _safe_float(hb_eq_q.get("mean_is_bps"), 0.0),
            "adverse_pause_vs_queue_miss_tradeoff": (
                "NET_SAVINGS_POSITIVE" if maker_queue_miss_usdt >= 0.0 else "NET_QUEUE_MISS_DRAG"
            ),
            "legacy_p574_backfill_drag_usdt": round(legacy_pnl, 4),
            "live_exec_win_rate_pct": _safe_float(live_sum.get("live_exec_win_rate_pct"), 0.0),
            "aligned_equity_curve_4h": eq_align,
        },
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def simulate_urgency_maker_to_ioc_replay(
    live: dict[str, Any],
    replay: dict[str, Any],
    *,
    ioc_fee_delta_bps: float = 3.0,
    ioc_half_spread_bps: float = 1.0,
    urgency_trigger_bps: float = 8.0,
    fee_stress_mult: float = 1.0,
) -> dict[str, Any]:
    cancelled_idem = [
        i for i in (live.get("idempotent_orders") or [])
        if any(tok in str(i.get("state") or "").upper() for tok in ("CANCEL", "REJECT"))
    ]
    filled_by_sym: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    for o in live.get("orders") or []:
        if str(o.get("status") or "").upper() in ("FILLED", "CLOSED", "PARTIALLY_FILLED"):
            dt = _parse_utc(o.get("dt_utc") or o.get("timestamp"))
            px = _safe_float(o.get("price"), 0.0)
            if dt is not None and px > 0.0:
                filled_by_sym[str(o.get("sym_norm") or _norm_sym(o.get("symbol")))].append((dt, px))

    close_panel: pd.DataFrame | None = replay.get("close_panel")
    panel_ms_q = (
        close_panel.index.as_unit("ms").asi8
        if (isinstance(close_panel, pd.DataFrame) and not close_panel.empty)
        else np.array([], dtype="int64")
    )

    unique_cancel_chains: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ci in cancelled_idem:
        dt = _parse_utc(ci.get("dt_utc") or ci.get("created_at"))
        sym = str(ci.get("sym_norm") or _norm_sym(ci.get("symbol")))
        req_px = _safe_float(ci.get("price"), 0.0)
        amt = _safe_float(ci.get("amount"), 0.0)
        side = str(ci.get("side") or "").upper()
        if dt is None or req_px <= 0.0 or amt <= 0.0:
            continue
        bar_dt = dt.replace(hour=(dt.hour // 4) * 4, minute=0, second=0, microsecond=0)
        chain_key = (sym, side, bar_dt.isoformat())
        if chain_key not in unique_cancel_chains:
            unique_cancel_chains[chain_key] = {
                "first_dt": dt,
                "last_dt": dt,
                "sym": sym,
                "side": side,
                "first_req_px": req_px,
                "max_amt": amt,
                "attempts": 1,
            }
        else:
            ch = unique_cancel_chains[chain_key]
            if dt < ch["first_dt"]:
                ch["first_dt"] = dt
                ch["first_req_px"] = req_px
            ch["last_dt"] = max(ch["last_dt"], dt)
            ch["max_amt"] = max(ch["max_amt"], amt)
            ch["attempts"] += 1

    for _flist in filled_by_sym.values():
        _flist.sort(key=lambda pair: pair[0])

    baseline_queue_miss_usdt = 0.0
    baseline_missed_fav_usdt = 0.0
    baseline_saved_adv_usdt = 0.0
    ioc_net_cost_usdt = 0.0
    ioc_taker_fee_delta_usdt = 0.0
    ioc_spread_cost_usdt = 0.0
    ioc_recovered_usdt = 0.0
    ioc_lost_adverse_guard_usdt = 0.0
    ioc_escalated_count = 0
    matched_chains = 0
    eff_fee_delta = float(ioc_fee_delta_bps) * float(fee_stress_mult)

    for ch in unique_cancel_chains.values():
        dt = ch["first_dt"]
        last_dt = ch["last_dt"]
        sym = ch["sym"]
        req_px = ch["first_req_px"]
        amt = ch["max_amt"]
        side = ch["side"]
        notional = req_px * amt
        next_px = 0.0
        for fdt, fpx in filled_by_sym.get(sym, []):
            sec_diff = (fdt - last_dt).total_seconds()
            if 0.0 < sec_diff <= 14400.0:
                next_px = fpx
                break
        if next_px <= 0.0 and len(panel_ms_q) > 0 and isinstance(close_panel, pd.DataFrame) and sym in close_panel.columns:
            dt_ms = int(dt.timestamp() * 1000)
            nxt_idx = int(np.searchsorted(panel_ms_q, dt_ms, side="right"))
            if nxt_idx < len(panel_ms_q):
                next_px = _safe_float(close_panel.iloc[nxt_idx][sym], 0.0)
        if next_px <= 0.0:
            continue
        matched_chains += 1
        sgn = 1.0 if side == "BUY" else -1.0
        opp = sgn * (req_px - next_px) * amt
        baseline_queue_miss_usdt += opp
        if opp < 0.0:
            baseline_missed_fav_usdt += opp
        else:
            baseline_saved_adv_usdt += opp

        should_cross = ch["attempts"] >= 2 and abs(opp) / max(notional, 1e-6) * 10000.0 >= float(urgency_trigger_bps)
        if should_cross:
            ioc_escalated_count += 1
            fee_d = notional * (eff_fee_delta / 10000.0)
            spr_d = notional * (float(ioc_half_spread_bps) / 10000.0)
            ioc_taker_fee_delta_usdt -= fee_d
            ioc_spread_cost_usdt -= spr_d
            ioc_net_cost_usdt += (-fee_d - spr_d)
            if opp < 0.0:
                ioc_recovered_usdt += (-opp)
            else:
                ioc_lost_adverse_guard_usdt += opp
        else:
            ioc_net_cost_usdt += opp

    net_improvement = ioc_net_cost_usdt - baseline_queue_miss_usdt
    return {
        "matched_chains": matched_chains,
        "ioc_escalated_chains": ioc_escalated_count,
        "fee_stress_mult": float(fee_stress_mult),
        "ioc_fee_delta_bps_effective": round(eff_fee_delta, 3),
        "ioc_half_spread_bps": float(ioc_half_spread_bps),
        "urgency_trigger_bps": float(urgency_trigger_bps),
        "baseline_pure_maker_queue_miss_usdt": round(baseline_queue_miss_usdt, 4),
        "baseline_missed_favorable_usdt": round(baseline_missed_fav_usdt, 4),
        "baseline_saved_adverse_usdt": round(baseline_saved_adv_usdt, 4),
        "ioc_policy_net_cost_usdt": round(ioc_net_cost_usdt, 4),
        "ioc_taker_fee_delta_usdt": round(ioc_taker_fee_delta_usdt, 4),
        "ioc_spread_cost_usdt": round(ioc_spread_cost_usdt, 4),
        "ioc_recovered_favorable_usdt": round(ioc_recovered_usdt, 4),
        "ioc_lost_adverse_guard_usdt": round(ioc_lost_adverse_guard_usdt, 4),
        "net_improvement_vs_baseline_usdt": round(net_improvement, 4),
    }


def build_digital_twin_report(
    *,
    db_path: Path | str | None = None,
    heartbeat_path: Path | str | None = None,
    market_cache_dir: Path | str | None = None,
    since_utc: str = "2026-12-23T00:00:00Z",
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[1]
    live = load_live_telemetry(db_path=db_path, heartbeat_path=heartbeat_path, since_utc=since_utc)
    start_eq = max(1.0, _safe_float((live.get("summary") or {}).get("start_equity_usdt"), 4934.86))
    replay = run_causal_offline_replay(
        market_cache_dir=market_cache_dir,
        start_utc=since_utc,
        initial_equity_usdt=start_eq,
    )
    drift = decompose_live_vs_replay_drift(live, replay) if replay.get("ok") else {"error": replay.get("error")}
    ioc_1x = simulate_urgency_maker_to_ioc_replay(live, replay, fee_stress_mult=1.0) if replay.get("ok") else {}
    ioc_15x = simulate_urgency_maker_to_ioc_replay(live, replay, fee_stress_mult=1.5) if replay.get("ok") else {}
    keep_ioc = bool(
        _safe_float(ioc_1x.get("net_improvement_vs_baseline_usdt"), 0.0) > 5.0
        and _safe_float(ioc_15x.get("net_improvement_vs_baseline_usdt"), 0.0) > 0.0
    )

    replay_clean = {
        k: v
        for k, v in replay.items()
        if k != "close_panel"
    }
    report: dict[str, Any] = {
        "schema_version": "p590_crypto_digital_twin_v2",
        "generated_at_utc": _utc_now_iso(),
        "live_order_entry_approved": False,
        "since_utc": live.get("since_utc"),
        "live_telemetry_summary": live.get("summary"),
        "heartbeat_snapshot": live.get("heartbeat"),
        "causal_offline_replay": replay_clean,
        "urgency_maker_to_ioc_ablation": {
            "baseline_1x_taker_delta": ioc_1x,
            "stress_1_5x_taker_delta": ioc_15x,
            "keep_or_revert_decision": "KEEP_URGENCY_IOC" if keep_ioc else "HOLD_PURE_MAKER_EX_ANTE_GATED",
            "note": (
                "Counterfactual replay on observed post-cancel bar drift uses ex-post next price; "
                "enable live CROSS_IOC only when ex-ante urgency estimate clears taker fee delta + spread."
            ),
        },
        **drift,
    }
    target = Path(out_path) if out_path is not None else (root_dir / "data_persistence" / "crypto_digital_twin_report.json")
    _atomic_write_json(target, report)
    return report
