from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_startup_heartbeat(
    *,
    pid: int,
    trading_mode: str,
    symbols: list[str],
    status: str = "STARTING",
) -> dict[str, Any]:
    return {
        "pid": int(pid),
        "cycle": 0,
        "status": str(status or "STARTING"),
        "trading_mode": str(trading_mode or ""),
        "symbols_configured": list(symbols),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cycle_latency_ms": 0.0,
        "latency_breakdown_ms": {
            "sync_pos_ms": 0.0,
            "ohlcv_ms": 0.0,
            "book_ticker_ms": 0.0,
            "open_orders_ms": 0.0,
            "fetch_ms": 0.0,
            "compute_ms": 0.0,
            "exec_ms": 0.0,
            "budget_exceeded": False,
        },
    }


def build_cycle_latency_report(
    *,
    total_ms: float,
    sync_pos_ms: float,
    ohlcv_ms: float,
    book_ticker_ms: float,
    open_orders_ms: float,
    compute_ms: float,
    budget_ms: float = 15000.0,
) -> dict[str, Any]:
    fetch_ms = max(0.0, sync_pos_ms + ohlcv_ms + book_ticker_ms + open_orders_ms)
    exec_ms = max(0.0, total_ms - fetch_ms - compute_ms)
    return {
        "cycle_latency_ms": round(float(total_ms), 2),
        "breakdown": {
            "sync_pos_ms": round(float(sync_pos_ms), 2),
            "ohlcv_ms": round(float(ohlcv_ms), 2),
            "book_ticker_ms": round(float(book_ticker_ms), 2),
            "open_orders_ms": round(float(open_orders_ms), 2),
            "fetch_ms": round(float(fetch_ms), 2),
            "compute_ms": round(float(compute_ms), 2),
            "exec_ms": round(float(exec_ms), 2),
            "budget_exceeded": bool(total_ms > budget_ms),
        },
    }
