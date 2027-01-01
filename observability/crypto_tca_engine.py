from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import quote as _url_quote

from data_persistence.state_paths import resolve_canonical_system_state_db
from quant_core.io_utils import atomic_write_json

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DB = Path(r"C:\quant_envs\state\system_state.db")
_DEFAULT_REPORT = _REPO_ROOT / "data_persistence" / "crypto_tca_report.json"
_P653_TCA_HARDENING = True
_P673_TCA_CHURN_AND_SQLITE_GUARD = True


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(val: Any, default: int, *, min_val: int = 1) -> int:
    if val is None or isinstance(val, bool):
        return max(min_val, default)
    try:
        f = float(val)
        out = int(f) if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        out = default
    return max(min_val, out)


def _parse_ts_sec(raw: Any) -> float | None:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = float(dt.timestamp())
        return ts if math.isfinite(ts) else None
    except (ValueError, OverflowError, OSError):
        return None


def analyze_crypto_tca(
    *,
    db_path: str | Path | None = None,
    output_path: str | Path | None = None,
    taker_baseline_bps: float = 5.0,
    rapid_churn_window_sec: float = 600.0,
    lookback_orders: int = 500,
) -> dict[str, Any]:
    target_db = Path(db_path) if db_path else resolve_canonical_system_state_db(_REPO_ROOT / "data_persistence" / "system_state.db")
    if not target_db.is_file():
        return {"ok": False, "error": "system_state_db_missing"}

    maker_fills = 0
    taker_fills = 0
    maker_notional = 0.0
    taker_notional = 0.0
    maker_fees = 0.0
    taker_fees = 0.0
    rejected_orders = 0
    partial_fills = 0
    maker_cohort_since = "2026-12-23"
    post_p557_maker = 0
    post_p557_taker = 0
    post_p557_notional = 0.0
    post_p557_fees = 0.0

    safe_lookback = _safe_int(lookback_orders, 500, min_val=10)
    safe_taker_bps = max(0.0, _safe_float(taker_baseline_bps, 5.0))
    safe_churn_window = max(0.0, _safe_float(rapid_churn_window_sec, 600.0))

    db_uri = f"file:{_url_quote(target_db.resolve().as_posix(), safe='/: '.strip())}?mode=ro"
    try:
        with closing(sqlite3.connect(db_uri, uri=True, timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                if r and r[0]
            }
            order_rows = (
                conn.execute(
                    """
                    SELECT id, symbol, side, order_type, status, price, amount, cost, fee, reason, timestamp
                    FROM orders
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_lookback,),
                ).fetchall()
                if "orders" in tables
                else []
            )
            trade_rows = (
                conn.execute(
                    """
                    SELECT id, symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp
                    FROM trade_logs
                    ORDER BY id ASC
                    """
                ).fetchall()
                if "trade_logs" in tables
                else []
            )
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"sqlite_error:{type(exc).__name__}"}

    for _oid, _sym, _side, otype, status, _px, _amt, cost, fee, _rsn, ts in order_rows:
        st_u = str(status or "").upper()
        ot_u = str(otype or "").upper()
        c_val = _safe_float(cost, 0.0)
        f_val = _safe_float(fee, 0.0)
        if "REJECT" in st_u:
            rejected_orders += 1
            continue
        if "PARTIAL" in st_u:
            partial_fills += 1
        if "FILLED" not in st_u or c_val <= 0.0:
            continue
        is_post_p557 = str(ts or "").strip() >= maker_cohort_since
        if ot_u == "LIMIT":
            maker_fills += 1
            maker_notional += c_val
            maker_fees += f_val
            if is_post_p557:
                post_p557_maker += 1
                post_p557_notional += c_val
                post_p557_fees += f_val
        else:
            taker_fills += 1
            taker_notional += c_val
            taker_fees += f_val
            if is_post_p557:
                post_p557_taker += 1
                post_p557_notional += c_val
                post_p557_fees += f_val

    open_events: dict[str, tuple[float, float, float, str]] = {}
    rapid_churn_events: list[dict[str, Any]] = []
    rapid_churn_pnl = 0.0
    rapid_churn_est_fee = 0.0
    by_sym_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"closes": 0, "wins": 0, "pnl": 0.0, "rapid_churn": 0})

    for _tid, sym, action, side, px, amt, pnl, _pnl_pct, rsn, ts in trade_rows:
        sym_s = str(sym or "").upper()
        act_u = str(action or "").upper()
        ts_sec = _parse_ts_sec(ts)
        px_v = _safe_float(px, 0.0)
        amt_v = _safe_float(amt, 0.0)
        if act_u == "OPEN" and ts_sec is not None:
            open_events[sym_s] = (ts_sec, px_v, amt_v, str(rsn or ""))
        elif act_u.startswith("CLOSE"):
            pnl_v = _safe_float(pnl, 0.0)
            st = by_sym_stats[sym_s]
            st["closes"] += 1
            if pnl_v > 0.0:
                st["wins"] += 1
            st["pnl"] += pnl_v
            prev_open = open_events.pop(sym_s, None) if act_u == "CLOSE" else open_events.get(sym_s)
            if prev_open is not None and ts_sec is not None:
                held_sec = ts_sec - prev_open[0]
                if 0.0 <= held_sec <= safe_churn_window:
                    open_notional = abs(prev_open[1] * prev_open[2])
                    close_notional = abs(px_v * amt_v)
                    est_rt_fee = (open_notional + close_notional) * (2.0 / 10000.0)
                    if not math.isfinite(est_rt_fee):
                        est_rt_fee = 0.0
                    rapid_churn_pnl += pnl_v
                    rapid_churn_est_fee += est_rt_fee
                    st["rapid_churn"] += 1
                    rapid_churn_events.append({
                        "symbol": sym_s,
                        "held_seconds": round(held_sec, 1),
                        "open_price": prev_open[1],
                        "close_price": px_v,
                        "close_amount": amt_v,
                        "realized_pnl": round(pnl_v, 4),
                        "est_rt_maker_fee_usdt": round(est_rt_fee, 4),
                        "reason": str(rsn or "")[:90],
                        "timestamp": str(ts or ""),
                    })

    total_notional = maker_notional + taker_notional
    total_fees = maker_fees + taker_fees
    avg_fee_bps = (total_fees / total_notional * 10000.0) if total_notional > 0.0 else 0.0
    baseline_fee_usdt = total_notional * (safe_taker_bps / 10000.0)
    fee_savings_usdt = baseline_fee_usdt - total_fees
    post_avg_bps = (post_p557_fees / post_p557_notional * 10000.0) if post_p557_notional > 0.0 else 0.0

    report = {
        "ok": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "db_path": str(target_db),
        "lookback_orders": len(order_rows),
        "overall": {
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "maker_ratio_pct": round(100.0 * maker_fills / max(1, maker_fills + taker_fills), 2),
            "rejected_orders": rejected_orders,
            "partial_fills": partial_fills,
            "total_notional_usdt": round(total_notional, 2),
            "total_fees_usdt": round(total_fees, 4),
            "avg_fee_bps": round(avg_fee_bps, 3),
            "taker_5bps_baseline_fee_usdt": round(baseline_fee_usdt, 4),
            "estimated_fee_savings_usdt": round(fee_savings_usdt, 4),
        },
        "post_p557_cohort": {
            "since_utc": maker_cohort_since,
            "maker_fills": post_p557_maker,
            "taker_fills": post_p557_taker,
            "maker_ratio_pct": round(100.0 * post_p557_maker / max(1, post_p557_maker + post_p557_taker), 2),
            "notional_usdt": round(post_p557_notional, 2),
            "fees_usdt": round(post_p557_fees, 4),
            "avg_fee_bps": round(post_avg_bps, 3),
        },
        "rapid_churn_audit": {
            "window_seconds": safe_churn_window,
            "rapid_churn_count": len(rapid_churn_events),
            "total_realized_pnl_usdt": round(rapid_churn_pnl, 4),
            "total_est_maker_fee_drag_usdt": round(rapid_churn_est_fee, 4),
            "events": rapid_churn_events[-15:],
        },
        "by_symbol_trade_logs": {
            k: {
                "closes": v["closes"],
                "win_rate_pct": round(100.0 * v["wins"] / max(1, v["closes"]), 2),
                "realized_pnl_usdt": round(v["pnl"], 4),
                "rapid_churn_count": v["rapid_churn"],
            }
            for k, v in sorted(by_sym_stats.items())
        },
    }
    if output_path is not None:
        atomic_write_json(Path(output_path), report, indent=2, ensure_ascii=False, allow_nan=False)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P585 Live Crypto TCA & Rapid-Churn Diagnostic Engine")
    parser.add_argument("--db-path", type=str, default=None)
    parser.add_argument("--output", type=str, default=str(_DEFAULT_REPORT))
    parser.add_argument("--lookback", type=int, default=500)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = analyze_crypto_tca(db_path=args.db_path, output_path=args.output, lookback_orders=args.lookback)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
