from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


def _safe_nonneg_ms(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return max(0.0, float(default))
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return max(0.0, float(default))
    return max(0.0, fv) if math.isfinite(fv) else max(0.0, float(default))


def _safe_pid(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return 0
    return max(0, int(fv)) if math.isfinite(fv) else 0


def build_startup_heartbeat(
    *,
    pid: int,
    trading_mode: str,
    symbols: list[str] | tuple[str, ...] | str | None,
    status: str = "STARTING",
) -> dict[str, Any]:
    if isinstance(symbols, str):
        sym_list = [symbols.strip()] if symbols.strip() else []
    elif isinstance(symbols, (list, tuple, set)):
        sym_list = [str(s).strip() for s in symbols if str(s or "").strip()]
    else:
        sym_list = []
    return {
        "pid": _safe_pid(pid),
        "cycle": 0,
        "status": str(status or "STARTING").strip() or "STARTING",
        "trading_mode": str(trading_mode or "").strip(),
        "symbols_configured": sym_list,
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


def sync_sqlite_bot_state(
    db_path: str,
    *,
    strategy_name: str,
    execution_mode: str,
    equity_usdt: float,
    net_exposure: float,
    open_positions_count: int,
) -> bool:
    import sqlite3
    from pathlib import Path

    target = Path(db_path)
    if not target.is_file():
        return False
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    eq_v = round(float(equity_usdt), 4) if math.isfinite(float(equity_usdt)) else 0.0
    exp_v = round(float(net_exposure), 6) if math.isfinite(float(net_exposure)) else 0.0
    updates = [
        ("bot_strategy_name", str(strategy_name or "CORE5_MULTI_SLEEVE_BLEND_CHOP05")),
        ("execution_mode", str(execution_mode or "BINANCE_TESTNET")),
        ("position", f"{exp_v:.6f}"),
        ("balance_usdt", f"{eq_v:.4f}"),
        ("open_positions_count", str(max(0, int(open_positions_count)))),
    ]
    conn = sqlite3.connect(str(target), timeout=5.0)
    try:
        tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "bot_state" not in tbls:
            return False
        cols = [r[1] for r in conn.execute("PRAGMA table_info(bot_state)").fetchall()]
        if len(cols) >= 3:
            kcol, vcol, tcol = cols[0], cols[1], cols[2]
            for k, v in updates:
                conn.execute(
                    f"INSERT INTO bot_state ({kcol}, {vcol}, {tcol}) VALUES (?, ?, ?) "
                    f"ON CONFLICT({kcol}) DO UPDATE SET {vcol}=excluded.{vcol}, {tcol}=excluded.{tcol}",
                    (k, v, ts),
                )
            conn.commit()
            return True
        return False
    finally:
        conn.close()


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
    tot = _safe_nonneg_ms(total_ms, 0.0)
    sp = _safe_nonneg_ms(sync_pos_ms, 0.0)
    oh = _safe_nonneg_ms(ohlcv_ms, 0.0)
    bt = _safe_nonneg_ms(book_ticker_ms, 0.0)
    oo = _safe_nonneg_ms(open_orders_ms, 0.0)
    comp = _safe_nonneg_ms(compute_ms, 0.0)
    bud = _safe_nonneg_ms(budget_ms, 15000.0)
    if bud <= 0.0:
        bud = 15000.0
    fetch_ms = max(0.0, sp + oh + bt + oo)
    exec_ms = max(0.0, tot - fetch_ms - comp)
    return {
        "cycle_latency_ms": round(tot, 2),
        "breakdown": {
            "sync_pos_ms": round(sp, 2),
            "ohlcv_ms": round(oh, 2),
            "book_ticker_ms": round(bt, 2),
            "open_orders_ms": round(oo, 2),
            "fetch_ms": round(fetch_ms, 2),
            "compute_ms": round(comp, 2),
            "exec_ms": round(exec_ms, 2),
            "budget_exceeded": bool(tot > bud),
        },
    }
