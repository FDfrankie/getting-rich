from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _safe_finite_float(raw_val: Any, default: float = 0.0) -> float:
    if raw_val is None or isinstance(raw_val, bool):
        return float(default)
    try:
        val = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return val if math.isfinite(val) else float(default)


def _safe_nonneg_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return max(0, int(default))
    try:
        val = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return max(0, int(default))
    if not math.isfinite(val):
        return max(0, int(default))
    return max(0, int(val))


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_symbols(symbols: Sequence[str] | str | None) -> List[str]:
    if not symbols:
        return []
    items = [symbols] if isinstance(symbols, str) else list(symbols)
    return sorted({str(s).strip().upper().replace("/", "") for s in items if str(s).strip()})


def simulate_maker_fill_sensitivity(
    turnover_events: int,
    notional_per_event: float = 1000.0,
    gross_pnl_usdt: float = 0.0,
    base_equity: float = 5000.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_taker_bps: float = 2.0,
    adverse_selection_bps: float = 1.0,
    fill_probs: Sequence[float] = (0.20, 0.40, 0.60, 0.80, 1.00),
    missed_edge_fraction: float = 0.15,
) -> Dict[str, Any]:
    n_events = _safe_nonneg_int(turnover_events, 0)
    notional = max(0.0, _safe_finite_float(notional_per_event, 1000.0))
    gross_pnl = _safe_finite_float(gross_pnl_usdt, 0.0)
    eq = max(1.0, _safe_finite_float(base_equity, 5000.0))
    mk_fee_bps = max(0.0, _safe_finite_float(maker_fee_bps, 2.0))
    tk_fee_bps = max(0.0, _safe_finite_float(taker_fee_bps, 5.0))
    tk_slip_bps = max(0.0, _safe_finite_float(slippage_taker_bps, 2.0))
    adv_bps = max(0.0, _safe_finite_float(adverse_selection_bps, 1.0))
    missed_frac = min(1.0, max(0.0, _safe_finite_float(missed_edge_fraction, 0.15)))
    if fill_probs is None or isinstance(fill_probs, (str, bytes)):
        probs_iter: Sequence[Any] = (0.20, 0.40, 0.60, 0.80, 1.00)
    else:
        try:
            probs_iter = list(fill_probs)
        except TypeError:
            probs_iter = (0.20, 0.40, 0.60, 0.80, 1.00)
    rows: List[Dict[str, Any]] = []
    for raw_p in probs_iter:
        p = min(1.0, max(0.0, _safe_finite_float(raw_p, 0.0)))
        maker_legs = n_events * p
        taker_legs = n_events * (1.0 - p)
        maker_fee = maker_legs * notional * (mk_fee_bps / 10000.0)
        taker_fee = taker_legs * notional * (tk_fee_bps / 10000.0)
        taker_slip = taker_legs * notional * (tk_slip_bps / 10000.0)
        adverse_cost = maker_legs * notional * (adv_bps / 10000.0)
        total_cost = maker_fee + taker_fee + taker_slip + adverse_cost
        missed_drag = max(0.0, gross_pnl) * missed_frac * (1.0 - p) * 0.5
        net_pnl = gross_pnl - total_cost - missed_drag
        net_ret_pct = (net_pnl / eq) * 100.0
        eff_bps = (total_cost / (n_events * notional) * 10000.0) if (n_events > 0 and notional > 0) else 0.0
        rows.append({
            "maker_fill_prob": round(p, 2),
            "maker_fee_usdt": round(maker_fee, 4),
            "taker_fee_usdt": round(taker_fee, 4),
            "taker_slippage_usdt": round(taker_slip, 4),
            "adverse_selection_usdt": round(adverse_cost, 4),
            "missed_edge_drag_usdt": round(missed_drag, 4),
            "total_exec_cost_usdt": round(total_cost, 4),
            "effective_cost_bps": round(eff_bps, 3),
            "net_pnl_usdt": round(net_pnl, 4),
            "net_return_pct": round(net_ret_pct, 4),
        })
    best = max(rows, key=lambda r: r["net_pnl_usdt"]) if rows else None
    all_taker_cost = n_events * notional * ((tk_fee_bps + tk_slip_bps) / 10000.0)
    all_taker_bps = (tk_fee_bps + tk_slip_bps) if (n_events > 0 and notional > 0.0) else 0.0
    all_taker_net = gross_pnl - all_taker_cost
    return {
        "turnover_events": n_events,
        "notional_per_event": round(notional, 2),
        "gross_pnl_usdt": round(gross_pnl, 4),
        "base_equity": round(eq, 2),
        "all_taker_baseline": {
            "total_exec_cost_usdt": round(all_taker_cost, 4),
            "effective_cost_bps": round(all_taker_bps, 3),
            "net_pnl_usdt": round(all_taker_net, 4),
        },
        "optimal_fill_prob": best["maker_fill_prob"] if best else 0.0,
        "max_savings_vs_taker_usdt": round(best["net_pnl_usdt"] - all_taker_net, 4) if best else 0.0,
        "curve": rows,
    }


def compute_implementation_shortfall(
    db_path: Path | str,
    slippage_alert_bps: float = 10.0,
    fee_ratio_alert: float = 0.35,
    *,
    since_utc: str | None = None,
    symbols: Sequence[str] | None = None,
) -> Dict[str, Any]:
    slippage_alert_bps = max(0.0, _safe_finite_float(slippage_alert_bps, 10.0))
    fee_ratio_alert = max(0.0, _safe_finite_float(fee_ratio_alert, 0.35))
    dp = Path(db_path)
    if not dp.is_file():
        return {"ok": False, "error": f"db_not_found:{dp}", "matched_orders": 0}
    try:
        conn = sqlite3.connect(f"{dp.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(dp), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "idempotent_orders" not in tables or "orders" not in tables:
            return {"ok": False, "error": "missing_required_tables", "matched_orders": 0}
        o_cols = {
            str(c[1]).lower()
            for c in conn.execute("PRAGMA table_info(orders)").fetchall()
            if c and len(c) > 1 and c[1]
        }
        _norm_syms = _normalize_symbols(symbols)
        _ord_wheres = [
            "exchange_order_id IS NOT NULL",
            "TRIM(exchange_order_id) != ''",
            "price IS NOT NULL AND price > 0",
            "UPPER(COALESCE(status, '')) IN ('FILLED', 'CLOSED', 'PARTIALLY_FILLED')",
        ]
        _sql_params: list[Any] = []
        if since_utc and "timestamp" in o_cols:
            _ord_wheres.append("timestamp >= ?")
            _sql_params.append(str(since_utc).strip())
        if _norm_syms and "symbol" in o_cols:
            _ph_s = ",".join("?" for _ in _norm_syms)
            _ord_wheres.append(f"UPPER(REPLACE(COALESCE(symbol, ''), '/', '')) IN ({_ph_s})")
            _sql_params.extend(_norm_syms)
        _idem_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(idempotent_orders)").fetchall() if len(r) > 1}
        _req_px_expr = (
            "CASE WHEN i.arrival_mid IS NOT NULL AND i.arrival_mid > 0 THEN i.arrival_mid ELSE i.price END"
            if "arrival_mid" in _idem_cols
            else "i.price"
        )
        rows = conn.execute(
            f"""
            SELECT i.exchange_order_id, i.symbol, i.side, i.order_type,
                   {_req_px_expr} AS req_price, o.price AS fill_price,
                   o.amount, o.cost, o.fee, o.status, o.timestamp
            FROM idempotent_orders i
            INNER JOIN (
                SELECT exchange_order_id,
                       MAX(price) AS price,
                       MAX(amount) AS amount,
                       MAX(cost) AS cost,
                       MAX(fee) AS fee,
                       MAX(status) AS status,
                       MAX(timestamp) AS timestamp
                FROM orders
                WHERE {' AND '.join(_ord_wheres)}
                GROUP BY exchange_order_id
            ) o ON i.exchange_order_id = o.exchange_order_id
            WHERE i.exchange_order_id IS NOT NULL
              AND TRIM(i.exchange_order_id) != ''
              AND {_req_px_expr} IS NOT NULL AND {_req_px_expr} > 0
            """,
            _sql_params,
        ).fetchall()
        total_matched = len(rows)
        is_bps_list: List[float] = []
        fee_bps_list: List[float] = []
        total_notional = 0.0
        total_fee = 0.0
        total_is_usdt = 0.0
        by_type: Dict[str, List[float]] = defaultdict(list)
        by_symbol: Dict[str, List[float]] = defaultdict(list)
        nonzero_drift_count = 0
        out_rows = 0
        for r in rows:
            req_px = _safe_finite_float(r["req_price"], 0.0)
            fill_px = _safe_finite_float(r["fill_price"], 0.0)
            if req_px <= 0.0 or fill_px <= 0.0:
                out_rows += 1
                continue
            amt = max(0.0, _safe_finite_float(r["amount"], 0.0))
            cost = _safe_finite_float(r["cost"], 0.0)
            if cost <= 0.0:
                cost = fill_px * amt
            fee = max(0.0, _safe_finite_float(r["fee"], 0.0))
            side = str(r["side"] or "").upper()
            otype = str(r["order_type"] or "UNKNOWN").upper()
            sym = str(r["symbol"] or "UNKNOWN").upper()
            if side == "BUY":
                raw_bps = (fill_px - req_px) / req_px * 10000.0
            elif side == "SELL":
                raw_bps = (req_px - fill_px) / req_px * 10000.0
            else:
                raw_bps = abs(fill_px - req_px) / req_px * 10000.0
            if not math.isfinite(raw_bps) or abs(raw_bps) > 5000.0:
                out_rows += 1
                continue
            if abs(raw_bps) > 1e-6:
                nonzero_drift_count += 1
            fee_bps = (fee / cost * 10000.0) if cost > 0 else 0.0
            is_bps_list.append(raw_bps)
            fee_bps_list.append(fee_bps)
            by_type[otype].append(raw_bps)
            by_symbol[sym].append(raw_bps)
            total_notional += cost
            total_fee += fee
            total_is_usdt += cost * (raw_bps / 10000.0)

        def _summary_stats(vals: Sequence[float]) -> Dict[str, float]:
            if not vals:
                return {"count": 0, "mean_bps": 0.0, "median_bps": 0.0, "p95_bps": 0.0, "abs_mean_bps": 0.0}
            s = sorted(vals)
            n = len(s)
            med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
            p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))
            return {
                "count": n,
                "mean_bps": round(sum(s) / n, 4),
                "median_bps": round(med, 4),
                "p95_bps": round(s[p95_idx], 4),
                "abs_mean_bps": round(sum(abs(x) for x in s) / n, 4),
            }

        overall_is = _summary_stats(is_bps_list)
        overall_fee_bps = (total_fee / total_notional * 10000.0) if total_notional > 0 else 0.0
        total_drag_bps = overall_is["mean_bps"] + overall_fee_bps

        type_breakdown = {k: _summary_stats(v) for k, v in sorted(by_type.items())}
        sym_breakdown = {
            k: _summary_stats(v)
            for k, v in sorted(by_symbol.items(), key=lambda kv: len(kv[1]), reverse=True)[:10]
        }

        alerts: List[str] = []
        if overall_is["mean_bps"] > slippage_alert_bps:
            alerts.append(f"HIGH_IMPLEMENTATION_SHORTFALL:{overall_is['mean_bps']:.2f}bps>{slippage_alert_bps:.2f}bps")
        if overall_is["p95_bps"] > slippage_alert_bps * 3.0:
            alerts.append(f"HIGH_TAIL_SLIPPAGE_P95:{overall_is['p95_bps']:.2f}bps")

        gross_abs = 0.0
        if "trade_logs" in tables:
            t_cols = {
                str(c[1]).lower()
                for c in conn.execute("PRAGMA table_info(trade_logs)").fetchall()
                if c and len(c) > 1 and c[1]
            }
            clauses = ["pnl IS NOT NULL"]
            t_params: list[Any] = []
            if "action" in t_cols:
                clauses.append("UPPER(COALESCE(action, '')) LIKE 'CLOSE%'")
            if "reason" in t_cols:
                clauses.append("LOWER(COALESCE(reason, '')) != 'unit_test'")
            if "exchange_order_id" in t_cols:
                clauses.append("UPPER(COALESCE(exchange_order_id, '')) NOT LIKE 'PAPER_%'")
            if since_utc and "timestamp" in t_cols:
                clauses.append("timestamp >= ?")
                t_params.append(str(since_utc).strip())
            if _norm_syms and "symbol" in t_cols:
                _t_ph = ",".join("?" for _ in _norm_syms)
                clauses.append(f"UPPER(REPLACE(COALESCE(symbol, ''), '/', '')) IN ({_t_ph})")
                t_params.extend(_norm_syms)
            t_rows = conn.execute(
                f"SELECT pnl FROM trade_logs WHERE {' AND '.join(clauses)}",
                t_params,
            ).fetchall()
            gross_abs = sum(abs(_safe_finite_float(r["pnl"], 0.0)) for r in t_rows if _safe_finite_float(r["pnl"], 0.0) != 0.0)
        fee_to_gross = (total_fee / gross_abs) if gross_abs > 0 else None
        if fee_to_gross is not None and fee_to_gross > fee_ratio_alert:
            alerts.append(f"HIGH_FEE_TO_ABS_PNL:{fee_to_gross:.3f}")

        maker_fills = 0
        taker_fills = 0
        o_cols = {
            str(c[1]).lower()
            for c in conn.execute("PRAGMA table_info(orders)").fetchall()
            if c and len(c) > 1 and c[1]
        }
        _otype_expr = "order_type" if "order_type" in o_cols else "'' AS order_type"
        all_ord_rows = conn.execute(
            f"SELECT {_otype_expr}, status, price, amount, cost, fee, timestamp FROM orders WHERE {' AND '.join(_ord_wheres)}",
            _sql_params,
        ).fetchall()
        post_p557_maker = 0
        post_p557_taker = 0
        post_p557_notional = 0.0
        post_p557_fee = 0.0
        p557_cutoff = "2026-12-23"
        for ar in all_ord_rows:
            _px = max(0.0, _safe_finite_float(ar["price"], 0.0))
            _am = max(0.0, _safe_finite_float(ar["amount"], 0.0))
            _co = _safe_finite_float(ar["cost"], 0.0)
            if _co <= 0.0:
                _co = _px * _am
            _fe = max(0.0, _safe_finite_float(ar["fee"], 0.0))
            _ot = str(ar["order_type"] or "").upper()
            _ts = str(ar["timestamp"] or "")
            _bps = (_fe / _co * 10000.0) if (_co > 0.0 and _fe > 0.0) else (-1.0)
            _is_mk = (_bps > 0.0 and _bps < 3.5) or (_bps <= 0.0 and _ot == "LIMIT")
            if _is_mk:
                maker_fills += 1
            else:
                taker_fills += 1
            if _ts >= p557_cutoff:
                post_p557_notional += max(0.0, _co)
                post_p557_fee += max(0.0, _fe)
                if _is_mk:
                    post_p557_maker += 1
                else:
                    post_p557_taker += 1
        _tot_fills_mt = maker_fills + taker_fills
        maker_ratio_pct = (maker_fills / _tot_fills_mt * 100.0) if _tot_fills_mt > 0 else 0.0
        taker_ratio_pct = (100.0 - maker_ratio_pct) if _tot_fills_mt > 0 else 0.0
        _cancel_wheres = [
            "UPPER(COALESCE(status, '')) IN ('CANCELED', 'CANCELLED', 'EXPIRED', 'PART_FILLED_CANCELED', 'PARTIALLY_CANCELED')"
        ]
        _cancel_params: list[Any] = []
        if since_utc and "timestamp" in o_cols:
            _cancel_wheres.append("timestamp >= ?")
            _cancel_params.append(str(since_utc).strip())
        if _norm_syms and "symbol" in o_cols:
            _c_ph = ",".join("?" for _ in _norm_syms)
            _cancel_wheres.append(f"UPPER(REPLACE(COALESCE(symbol, ''), '/', '')) IN ({_c_ph})")
            _cancel_params.extend(_norm_syms)
        _cancel_cnt = int(
            conn.execute(
                f"SELECT COUNT(*) FROM orders WHERE {' AND '.join(_cancel_wheres)}",
                _cancel_params,
            ).fetchone()[0]
        )
        cancel_replace_rate = (_cancel_cnt / max(1, _tot_fills_mt + _cancel_cnt))
        _p557_tot = post_p557_maker + post_p557_taker
        post_p557_cohort = {
            "cutoff_date": p557_cutoff,
            "maker_fills": post_p557_maker,
            "taker_fills": post_p557_taker,
            "maker_ratio_pct": round((post_p557_maker / _p557_tot * 100.0) if _p557_tot > 0 else 0.0, 2),
            "avg_fee_bps": round((post_p557_fee / post_p557_notional * 10000.0) if post_p557_notional > 0.0 else 0.0, 3),
        }

        return {
            "ok": True,
            "updated_at_utc": _utc_now_iso(),
            "db_path": str(dp),
            "matched_orders": total_matched,
            "outliers_dropped": out_rows,
            "nonzero_drift_orders": nonzero_drift_count,
            "total_notional_usdt": round(total_notional, 4),
            "total_fee_usdt": round(total_fee, 4),
            "total_is_usdt": round(total_is_usdt, 4),
            "avg_fee_bps": round(overall_fee_bps, 4),
            "total_exec_drag_bps": round(total_drag_bps, 4),
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "maker_ratio_pct": round(maker_ratio_pct, 2),
            "taker_ratio_pct": round(taker_ratio_pct, 2),
            "cancel_replace_rate": round(cancel_replace_rate, 4),
            "arrival_mid_is_bps": overall_is["mean_bps"],
            "post_p557_cohort": post_p557_cohort,
            "implementation_shortfall": overall_is,
            "by_order_type": type_breakdown,
            "top_symbols": sym_breakdown,
            "alerts": alerts,
        }
    finally:
        conn.close()


def atomic_write_drift_report(out_path: Path | str, payload: Dict[str, Any]) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    clean_payload = _sanitize_json_value(payload)
    try:
        text = json.dumps(clean_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def refresh_execution_drift_report(
    db_path: Path | str | None = None,
    out_path: Path | str | None = None,
    *,
    runtime_telemetry: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    from data_persistence.state_paths import resolve_canonical_system_state_db

    base_dir = Path(__file__).resolve().parent.parent
    dp = Path(db_path) if db_path is not None else resolve_canonical_system_state_db(
        base_dir / "data_persistence" / "system_state.db"
    )
    op = Path(out_path) if out_path is not None else (base_dir / "data_persistence" / "execution_drift_report.json")
    is_rep = compute_implementation_shortfall(dp)
    payload: Dict[str, Any] = {
        "updated_at_utc": _utc_now_iso(),
        "implementation_shortfall": is_rep,
    }
    if isinstance(runtime_telemetry, dict) and runtime_telemetry:
        payload["runtime_maker_telemetry"] = dict(runtime_telemetry)
    atomic_write_drift_report(op, payload)
    return payload
