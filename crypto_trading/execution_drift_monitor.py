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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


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
    n_events = max(0, int(turnover_events))
    notional = max(0.0, float(notional_per_event))
    eq = max(1.0, float(base_equity))
    rows: List[Dict[str, Any]] = []
    for raw_p in fill_probs:
        p = min(1.0, max(0.0, float(raw_p)))
        maker_legs = n_events * p
        taker_legs = n_events * (1.0 - p)
        maker_fee = maker_legs * notional * (maker_fee_bps / 10000.0)
        taker_fee = taker_legs * notional * (taker_fee_bps / 10000.0)
        taker_slip = taker_legs * notional * (slippage_taker_bps / 10000.0)
        adverse_cost = maker_legs * notional * (adverse_selection_bps / 10000.0)
        total_cost = maker_fee + taker_fee + taker_slip + adverse_cost
        missed_drag = max(0.0, gross_pnl_usdt) * missed_edge_fraction * (1.0 - p) * 0.5
        net_pnl = gross_pnl_usdt - total_cost - missed_drag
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
    all_taker = next((r for r in rows if r["maker_fill_prob"] == 0.0), None)
    if all_taker is None:
        all_taker_cost = n_events * notional * ((taker_fee_bps + slippage_taker_bps) / 10000.0)
        all_taker_bps = taker_fee_bps + slippage_taker_bps
        all_taker_net = gross_pnl_usdt - all_taker_cost
    else:
        all_taker_cost = all_taker["total_exec_cost_usdt"]
        all_taker_bps = all_taker["effective_cost_bps"]
        all_taker_net = all_taker["net_pnl_usdt"]
    return {
        "turnover_events": n_events,
        "notional_per_event": round(notional, 2),
        "gross_pnl_usdt": round(gross_pnl_usdt, 4),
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
) -> Dict[str, Any]:
    dp = Path(db_path)
    if not dp.exists():
        return {"ok": False, "error": f"db_not_found:{dp}", "matched_orders": 0}
    try:
        conn = sqlite3.connect(f"file:{dp.as_posix()}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(dp), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "idempotent_orders" not in tables or "orders" not in tables:
            return {"ok": False, "error": "missing_required_tables", "matched_orders": 0}
        rows = conn.execute(
            """
            SELECT i.exchange_order_id, i.symbol, i.side, i.order_type,
                   i.price AS req_price, o.price AS fill_price,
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
                WHERE exchange_order_id IS NOT NULL
                  AND TRIM(exchange_order_id) != ''
                  AND price IS NOT NULL AND price > 0
                  AND UPPER(COALESCE(status, '')) IN ('FILLED', 'CLOSED', 'PARTIALLY_FILLED')
                GROUP BY exchange_order_id
            ) o ON i.exchange_order_id = o.exchange_order_id
            WHERE i.exchange_order_id IS NOT NULL
              AND TRIM(i.exchange_order_id) != ''
              AND i.price IS NOT NULL AND i.price > 0
            """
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
            req_px = float(r["req_price"])
            fill_px = float(r["fill_price"])
            amt = float(r["amount"] or 0.0)
            cost = float(r["cost"] or (fill_px * amt))
            if cost <= 0.0:
                cost = fill_px * max(amt, 0.0)
            fee = float(r["fee"] or 0.0)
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
            if "action" in t_cols:
                clauses.append("UPPER(COALESCE(action, '')) LIKE 'CLOSE%'")
            if "reason" in t_cols:
                clauses.append("LOWER(COALESCE(reason, '')) != 'unit_test'")
            if "exchange_order_id" in t_cols:
                clauses.append("UPPER(COALESCE(exchange_order_id, '')) NOT LIKE 'PAPER_%'")
            t_rows = conn.execute(f"SELECT pnl FROM trade_logs WHERE {' AND '.join(clauses)}").fetchall()
            gross_abs = sum(abs(float(r["pnl"])) for r in t_rows if float(r["pnl"]) != 0.0)
        fee_to_gross = (total_fee / gross_abs) if gross_abs > 0 else None
        if fee_to_gross is not None and fee_to_gross > fee_ratio_alert:
            alerts.append(f"HIGH_FEE_TO_ABS_PNL:{fee_to_gross:.3f}")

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
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p)
