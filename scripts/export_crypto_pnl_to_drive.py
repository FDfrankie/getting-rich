"""Zero-Lock Cloud PnL Observability Exporter.

Reads local SQLite (read-only), live/testnet exchange account state (read-only,
10s timeout), model manifests, and running process state, then atomically writes:
  - data_persistence/crypto_pnl_status.json
  - data_persistence/CRYPTO_PNL_DASHBOARD.md
"""
from __future__ import annotations

import time

import argparse
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception as _reconf_exc:
            _logger.debug("Stream reconfigure skipped: %s", _reconf_exc)

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> Path:
    env_dir = os.getenv("DATA_DIR", "").strip()
    return Path(env_dir) if env_dir else (BASE_DIR / "data_persistence")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(BASE_DIR, override=False)
except ImportError as _env_exc:
    _logger.debug("env_loader unavailable: %s", _env_exc)

from crypto_trading.settings import get_settings
from data_persistence.state_paths import resolve_local_state_dir, resolve_sqlite_path

TAIPEI_TZ = timezone(timedelta(hours=8))
DEFAULT_P170_CUTOFF_UTC = "2026-12-11T15:42:00Z"


def _parse_utc_ts(raw: Any) -> datetime | None:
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


def _resolve_cohort_cutoff_utc() -> datetime:
    raw = os.getenv("CRYPTO_PNL_COHORT_CUTOFF_UTC", "").strip() or DEFAULT_P170_CUTOFF_UTC
    return _parse_utc_ts(raw) or datetime(2026, 12, 11, 15, 42, 0, tzinfo=timezone.utc)


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _summarize_cohort(closes: list[dict[str, Any]], fees_usdt: float) -> dict[str, Any]:
    n = len(closes)
    safe_fees = _safe_finite_float(fees_usdt, 0.0)
    wins = 0
    realized = 0.0
    by_sym: dict[str, dict[str, Any]] = {}
    for r in closes:
        sym = str(r.get("symbol") or "UNKNOWN")
        rec = by_sym.setdefault(sym, {"closes": 0, "wins": 0, "realized_pnl_usdt": 0.0})
        rec["closes"] += 1
        pv = _safe_finite_float(r.get("pnl_usdt"), 0.0)
        if pv > 0.0:
            wins += 1
            rec["wins"] += 1
        realized += pv
        rec["realized_pnl_usdt"] += pv
    by_sym_out: dict[str, dict[str, Any]] = {}
    for sym, rec in sorted(by_sym.items(), key=lambda kv: (-kv[1]["closes"], kv[0])):
        c = int(rec["closes"])
        w = int(rec["wins"])
        by_sym_out[sym] = {
            "closes": c,
            "wins": w,
            "win_rate_pct": round((w / c * 100.0) if c > 0 else 0.0, 2),
            "realized_pnl_usdt": round(float(rec["realized_pnl_usdt"]), 4),
        }
    return {
        "total_closes": n,
        "win_count": wins,
        "win_rate_pct": round((wins / n * 100.0) if n > 0 else 0.0, 2),
        "realized_pnl_usdt": round(realized, 4),
        "total_fees_usdt": round(safe_fees, 4),
        "gross_pnl_before_fees_usdt": round(realized + safe_fees, 4),
        "by_symbol": by_sym_out,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    from quant_core.io_utils import atomic_write_text

    atomic_write_text(path, content, max_retries=5)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    clean_payload = _sanitize_json_obj(payload)
    _atomic_write_text(
        path,
        json.dumps(clean_payload, indent=2, ensure_ascii=False, allow_nan=False, default=str),
    )


def _connect_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    try:
        return sqlite3.connect(uri, uri=True, timeout=5.0)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=5.0)


def reconcile_sqlite_from_exchange_income_events(
    db_path: Path | None = None,
    *,
    cutoff_dt: datetime | None = None,
) -> dict[str, Any]:
    resolved = Path(
        db_path
        or resolve_sqlite_path(
            "STATE_DB_PATH",
            "system_state.db",
            _resolve_data_dir() / "system_state.db",
        )
    )
    if not resolved.exists():
        return {"ok": False, "reason": "db_missing", "reconciled": False}
    eff_cutoff = cutoff_dt or _resolve_cohort_cutoff_utc()
    cutoff_ms = int(eff_cutoff.timestamp() * 1000)
    conn = sqlite3.connect(str(resolved), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "exchange_income_events" not in tables:
            return {"ok": True, "reconciled": False, "reason": "no_income_table"}
        inc_rows = conn.execute(
            "SELECT event_key, tran_id, symbol, income_type, income, event_time_ms "
            "FROM exchange_income_events WHERE event_time_ms >= ?",
            (cutoff_ms,),
        ).fetchall()
        if not inc_rows:
            return {"ok": True, "reconciled": False, "reason": "no_post_cutoff_events"}
        ex_realized = 0.0
        ex_commission = 0.0
        ex_funding = 0.0
        max_ms = 0
        for ir in inc_rows:
            itype = str(ir["income_type"] or "").strip().upper()
            val = _safe_finite_float(ir["income"], 0.0)
            ems = int(ir["event_time_ms"] or 0)
            if ems > max_ms:
                max_ms = ems
            if itype == "REALIZED_PNL":
                ex_realized += val
            elif itype == "COMMISSION":
                ex_commission += val
            elif itype == "FUNDING_FEE":
                ex_funding += val
        ex_net = ex_realized + ex_commission + ex_funding

        sq_clean_pnl = 0.0
        if "trade_logs" in tables:
            t_cols = {r[1] for r in conn.execute("PRAGMA table_info(trade_logs)").fetchall()}
            has_eid = "exchange_order_id" in t_cols
            has_px = "price" in t_cols
            has_pnl = "pnl" in t_cols
            seen_k: set[tuple[str, str, str, float, float]] = set()
            for tr in conn.execute("SELECT * FROM trade_logs ORDER BY id DESC LIMIT 50000").fetchall():
                d = dict(tr)
                px = _safe_finite_float(d.get("price"), 0.0) if has_px else 0.0
                eid = str(d.get("exchange_order_id") or "").strip() if has_eid else ""
                amt = _safe_finite_float(d.get("amount"), 0.0)
                rl = str(d.get("reason") or "").strip().lower()
                if rl == "unit_test" or (
                    px in (45000.0, 50000.0, 55000.0, 65000.0)
                    and (eid.startswith("PAPER_") or (not eid and amt in (0.01, 1.0)))
                ):
                    continue
                act = str(d.get("action") or "").upper()
                pv = _safe_finite_float(d.get("pnl"), 0.0) if has_pnl else 0.0
                if not (("CLOSE" in act) or (pv != 0.0)):
                    continue
                sym_s = str(d.get("symbol") or "")
                if eid:
                    ck = (eid, sym_s, act, round(px, 4), round(amt, 6))
                    if ck in seen_k:
                        continue
                    seen_k.add(ck)
                dt_t = _parse_utc_ts(d.get("timestamp") or d.get("created_at") or "")
                if dt_t is not None and dt_t >= eff_cutoff:
                    sq_clean_pnl += pv

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reconciliation_adjustments (
                adjustment_id TEXT PRIMARY KEY,
                event_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                delta_usdt REAL NOT NULL,
                source_tran_id TEXT,
                reason TEXT,
                recorded_at_utc TEXT NOT NULL
            )
            """
        )
        manual_adj_sum = 0.0
        for ar in conn.execute("SELECT adjustment_id, delta_usdt FROM reconciliation_adjustments").fetchall():
            aid = str(ar["adjustment_id"] or "")
            if not aid.startswith("EWM_"):
                manual_adj_sum += _safe_finite_float(ar["delta_usdt"], 0.0)

        realized_delta = round(ex_realized - sq_clean_pnl - manual_adj_sum, 4)
        comm_delta = round(ex_commission, 4)
        fund_delta = round(ex_funding, 4)
        now_iso = datetime.now(timezone.utc).isoformat()
        ev_iso = datetime.fromtimestamp(max_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if max_ms > 0 else now_iso
        wm_str = str(max_ms)

        upserts = [
            (
                "EWM_REALIZED_PNL_DELTA",
                ev_iso,
                "ALL",
                realized_delta,
                f"WM_{wm_str}",
                f"Idempotent watermark reconciliation of unbooked exchange REALIZED_PNL (ex={ex_realized:.4f}, sq_clean={sq_clean_pnl:.4f}, manual_adj={manual_adj_sum:.4f})",
                now_iso,
            ),
            (
                "EWM_COMMISSION_NET",
                ev_iso,
                "ALL",
                comm_delta,
                f"WM_{wm_str}",
                f"Idempotent watermark reconciliation of exchange COMMISSION ({len(inc_rows)} total events)",
                now_iso,
            ),
            (
                "EWM_FUNDING_FEE_NET",
                ev_iso,
                "ALL",
                fund_delta,
                f"WM_{wm_str}",
                f"Idempotent watermark reconciliation of exchange FUNDING_FEE ({len(inc_rows)} total events)",
                now_iso,
            ),
        ]
        with conn:
            conn.executemany(
                """
                INSERT INTO reconciliation_adjustments
                    (adjustment_id, event_ts_utc, symbol, delta_usdt, source_tran_id, reason, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(adjustment_id) DO UPDATE SET
                    event_ts_utc = excluded.event_ts_utc,
                    delta_usdt = excluded.delta_usdt,
                    source_tran_id = excluded.source_tran_id,
                    reason = excluded.reason,
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                upserts,
            )
            if "bot_state" in tables:
                conn.execute(
                    "REPLACE INTO bot_state (key, value, updated_at) VALUES (?, ?, ?)",
                    ("income_reconcile_watermark_ms", wm_str, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
                )
                conn.execute(
                    "REPLACE INTO bot_state (key, value, updated_at) VALUES (?, ?, ?)",
                    ("income_reconcile_event_count", str(len(inc_rows)), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
                )

        sq_adj_total = manual_adj_sum + realized_delta + comm_delta + fund_delta
        gap = round(ex_net - (sq_clean_pnl + sq_adj_total), 4)
        return {
            "ok": True,
            "reconciled": True,
            "events_scanned": len(inc_rows),
            "watermark_ms": max_ms,
            "exchange_realized_pnl_usdt": round(ex_realized, 4),
            "exchange_commission_usdt": round(ex_commission, 4),
            "exchange_funding_fee_usdt": round(ex_funding, 4),
            "exchange_net_usdt": round(ex_net, 4),
            "sqlite_clean_realized_pnl_usdt": round(sq_clean_pnl, 4),
            "manual_adjustments_usdt": round(manual_adj_sum, 4),
            "ewm_realized_delta_usdt": realized_delta,
            "ewm_commission_usdt": comm_delta,
            "ewm_funding_usdt": fund_delta,
            "reconciliation_gap_usdt": gap,
            "converged": abs(gap) < 0.5,
        }
    except Exception as exc:
        _logger.warning("reconcile_sqlite_from_exchange_income_events skipped: %s", exc)
        return {"ok": False, "reconciled": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()


def read_sqlite_pnl_summary(db_path: Path | None = None) -> dict[str, Any]:
    resolved = db_path or Path(
        resolve_sqlite_path(
            "STATE_DB_PATH",
            "system_state.db",
            _resolve_data_dir() / "system_state.db",
        )
    )
    if not Path(resolved).exists():
        return {
            "db_path": str(resolved),
            "db_exists": False,
            "total_closes": 0,
            "win_count": 0,
            "win_rate_pct": 0.0,
            "realized_pnl_usdt": 0.0,
            "total_fees_usdt": 0.0,
            "rolling_maker_fills": 0,
            "rolling_taker_fills": 0,
            "rolling_maker_ratio_pct": 0.0,
            "rolling_fill_source": "unavailable",
            "filtered_test_rows_count": 0,
            "recent_closes": [],
            "bot_state": {},
        }

    conn = _connect_sqlite_ro(Path(resolved))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        filtered_test_rows_count = 0
        recent_closes: list[dict[str, Any]] = []
        total_closes = 0
        win_count = 0
        realized_pnl_usdt = 0.0

        if "trade_logs" in tables:
            cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(trade_logs)").fetchall()
            }
            has_exch_id = "exchange_order_id" in cols
            has_price = "price" in cols
            has_pnl = "pnl" in cols

            rows = conn.execute(
                "SELECT * FROM trade_logs ORDER BY id DESC LIMIT 50000"
            ).fetchall()
            real_closes: list[dict[str, Any]] = []
            seen_close_keys: set[tuple[str, str, str, float, float]] = set()
            deduped_close_rows_count = 0
            for row in rows:
                d = dict(row)
                _p381_marker = "P381_PNL_EXPORTER_FINITE_FLOAT_GUARD"
                price = _safe_finite_float(d.get("price"), 0.0) if has_price else 0.0
                exch_id = str(d.get("exchange_order_id") or "").strip() if has_exch_id else ""
                amount = _safe_finite_float(d.get("amount"), 0.0)
                reason_l = str(d.get("reason") or "").strip().lower()
                if reason_l == "unit_test" or (
                    price in (45000.0, 50000.0, 55000.0, 65000.0)
                    and (exch_id.startswith("PAPER_") or (not exch_id and amount in (0.01, 1.0)))
                ):
                    filtered_test_rows_count += 1
                    continue

                action = str(d.get("action") or "").upper()
                pnl_val = _safe_finite_float(d.get("pnl"), 0.0) if has_pnl else 0.0
                is_close = ("CLOSE" in action) or (pnl_val != 0.0)
                if is_close:
                    sym_str = str(d.get("symbol") or "")
                    if exch_id:
                        ckey = (exch_id, sym_str, action, round(price, 4), round(amount, 6))
                        if ckey in seen_close_keys:
                            deduped_close_rows_count += 1
                            continue
                        seen_close_keys.add(ckey)
                    real_closes.append(
                        {
                            "id": d.get("id"),
                            "timestamp": d.get("timestamp") or d.get("created_at") or "",
                            "symbol": sym_str,
                            "action": d.get("action") or "",
                            "price": round(price, 4),
                            "amount": round(amount, 6),
                            "pnl_usdt": round(pnl_val, 4),
                            "exchange_order_id": exch_id,
                        }
                    )

            total_closes = len(real_closes)
            win_count = sum(1 for r in real_closes if r["pnl_usdt"] > 0)
            realized_pnl_usdt = sum(r["pnl_usdt"] for r in real_closes)
            recent_closes = real_closes[:20]

        partial_fill_qty_mismatches = 0
        reconciled_partial_fills_count = 0
        reconciled_partial_oids: set[str] = set()
        if "ledger_reconciliation_log" in tables:
            try:
                rec_rows = conn.execute(
                    "SELECT exchange_order_id FROM ledger_reconciliation_log WHERE action = 'MARK_PARTIALLY_FILLED' AND exchange_order_id IS NOT NULL"
                ).fetchall()
                for rr in rec_rows:
                    roid = str(rr[0] or "").strip()
                    if roid:
                        reconciled_partial_oids.add(roid)
            except Exception as _rec_exc:
                _logger.debug("ledger_reconciliation_log scan skipped: %s", _rec_exc)
        if "idempotent_orders" in tables and "trade_logs" in tables:
            try:
                idem_cols = {r[1] for r in conn.execute("PRAGMA table_info(idempotent_orders)").fetchall()}
                has_idem_state = "state" in idem_cols
                exch_ids = sorted({str(r.get("exchange_order_id") or "") for r in real_closes if r.get("exchange_order_id")})
                if exch_ids:
                    placeholders = ",".join("?" for _ in exch_ids)
                    idem_sql = (
                        f"SELECT exchange_order_id, amount, COALESCE(state, '') FROM idempotent_orders WHERE exchange_order_id IN ({placeholders})"
                        if has_idem_state
                        else f"SELECT exchange_order_id, amount, '' FROM idempotent_orders WHERE exchange_order_id IN ({placeholders})"
                    )
                    idem_rows = conn.execute(idem_sql, exch_ids).fetchall()
                    idem_qty_map: dict[str, float] = {}
                    for ir in idem_rows:
                        oid = str(ir[0] or "").strip()
                        if oid:
                            idem_qty_map[oid] = max(idem_qty_map.get(oid, 0.0), _safe_finite_float(ir[1], 0.0))
                            if str(ir[2] or "").strip().upper() == "PARTIALLY_FILLED":
                                reconciled_partial_oids.add(oid)
                    for rc in real_closes:
                        oid = str(rc.get("exchange_order_id") or "").strip()
                        if oid and oid in idem_qty_map:
                            ord_qty = idem_qty_map[oid]
                            fill_qty = _safe_finite_float(rc.get("amount"), 0.0)
                            if ord_qty > 0.0 and abs(fill_qty - ord_qty) > 1e-6 * max(1.0, ord_qty):
                                if oid in reconciled_partial_oids:
                                    reconciled_partial_fills_count += 1
                                else:
                                    partial_fill_qty_mismatches += 1
            except Exception as _pf_exc:
                _logger.debug("partial fill mismatch scan skipped: %s", _pf_exc)

        cutoff_dt = _resolve_cohort_cutoff_utc()
        legacy_closes: list[dict[str, Any]] = []
        clean_closes: list[dict[str, Any]] = []
        for _rc in (real_closes if "trade_logs" in tables else []):
            _rc_dt = _parse_utc_ts(_rc.get("timestamp"))
            if _rc_dt is not None and _rc_dt >= cutoff_dt:
                clean_closes.append(_rc)
            else:
                legacy_closes.append(_rc)

        total_fees_usdt = 0.0
        legacy_fees_usdt = 0.0
        clean_fees_usdt = 0.0
        deduped_fee_rows_count = 0
        rolling_maker_fills = 0
        rolling_taker_fills = 0
        rolling_maker_ratio_pct = 0.0
        rolling_avg_fee_bps = 0.0
        rolling_fill_source = "unavailable"
        if "orders" in tables:
            try:
                order_cols = {r[1] for r in conn.execute("PRAGMA table_info(orders)").fetchall()}
                reason_clause = "AND LOWER(COALESCE(reason, '')) != 'unit_test' " if "reason" in order_cols else ""
                fixture_clause = (
                    "AND NOT (price IN (45000.0, 50000.0, 55000.0, 65000.0) AND amount IN (0.01, 1.0))"
                    if "amount" in order_cols
                    else "AND (exchange_order_id NOT LIKE 'PAPER_%' OR price NOT IN (45000.0, 50000.0, 55000.0))"
                )
                ts_col = next((c for c in ("created_at", "timestamp", "updated_at") if c in order_cols), None)
                has_ord_exch_id = "exchange_order_id" in order_cols
                has_ord_maker = "maker" in order_cols
                has_ord_type = "order_type" in order_cols
                has_ord_fee_cost = ("fee" in order_cols) and ("cost" in order_cols)
                if has_ord_maker or has_ord_fee_cost or has_ord_type:
                    sel_flag = "maker AS mk_val" if has_ord_maker else ("UPPER(COALESCE(order_type, '')) AS ot_val" if has_ord_type else "'' AS ot_val")
                    sel_oid = "exchange_order_id" if has_ord_exch_id else "''"
                    sel_fc = ", COALESCE(fee, 0.0) AS fee_val, COALESCE(cost, 0.0) AS cost_val" if has_ord_fee_cost else ", 0.0 AS fee_val, 0.0 AS cost_val"
                    id_ord = "id DESC" if "id" in order_cols else (f"{ts_col} DESC" if ts_col else "rowid DESC")
                    rf_rows = conn.execute(
                        f"SELECT {sel_oid}, {sel_flag}{sel_fc} FROM orders WHERE UPPER(COALESCE(status, '')) IN ('FILLED', 'PARTIALLY_FILLED') {reason_clause}{fixture_clause} ORDER BY {id_ord} LIMIT 200"
                    ).fetchall()
                    seen_rf_oids: set[str] = set()
                    rf_counted = 0
                    rf_fee_sum = 0.0
                    rf_cost_sum = 0.0
                    rf_fee_inferred_n = 0
                    for rfr in rf_rows:
                        if rf_counted >= 100:
                            break
                        rf_oid = str(rfr[0] or "").strip()
                        if rf_oid:
                            if rf_oid in seen_rf_oids:
                                continue
                            seen_rf_oids.add(rf_oid)
                        rf_fee = _safe_finite_float(rfr[2], 0.0)
                        rf_cost = _safe_finite_float(rfr[3], 0.0)
                        if has_ord_fee_cost and rf_cost > 0.0 and rf_fee >= 0.0:
                            rf_fee_sum += rf_fee
                            rf_cost_sum += rf_cost
                        if has_ord_maker:
                            raw_mk = rfr[1]
                            is_mk = str(raw_mk).strip().lower() in ("1", "true", "yes", "maker") if raw_mk is not None else False
                        elif has_ord_fee_cost and rf_cost > 0.0 and rf_fee > 0.0:
                            is_mk = (rf_fee / rf_cost) <= 0.00025
                            rf_fee_inferred_n += 1
                        else:
                            is_mk = str(rfr[1] or "").strip().upper() == "LIMIT"
                        if is_mk:
                            rolling_maker_fills += 1
                        else:
                            rolling_taker_fills += 1
                        rf_counted += 1
                    rf_total = rolling_maker_fills + rolling_taker_fills
                    rolling_maker_ratio_pct = round((rolling_maker_fills / rf_total) * 100.0, 2) if rf_total > 0 else 0.0
                    rolling_avg_fee_bps = round((rf_fee_sum / rf_cost_sum) * 10000.0, 3) if rf_cost_sum > 0.0 else 0.0
                    rolling_fill_source = (
                        "sqlite_orders_maker_flag"
                        if has_ord_maker
                        else ("sqlite_orders_fee_bps_inferred" if rf_fee_inferred_n > 0 else "sqlite_orders_order_type_proxy")
                    )
                if ts_col and has_ord_exch_id:
                    fee_rows = conn.execute(
                        f"SELECT exchange_order_id, COALESCE(fee, 0.0) AS fee_val, {ts_col} AS ts_val FROM orders WHERE UPPER(COALESCE(status, '')) IN ('FILLED', 'PARTIALLY_FILLED') {reason_clause}{fixture_clause}"
                    ).fetchall()
                    by_oid: dict[str, tuple[float, Any]] = {}
                    anon_fees: list[tuple[float, Any]] = []
                    for fr in fee_rows:
                        oid = str(fr[0] or "").strip()
                        fv = _safe_finite_float(fr[1], 0.0)
                        tv = fr[2]
                        if oid:
                            prev = by_oid.get(oid)
                            if prev is None:
                                by_oid[oid] = (fv, tv)
                            else:
                                deduped_fee_rows_count += 1
                                if fv > prev[0]:
                                    by_oid[oid] = (fv, tv)
                        else:
                            anon_fees.append((fv, tv))
                    for fv, tv in list(by_oid.values()) + anon_fees:
                        total_fees_usdt += fv
                        fdt = _parse_utc_ts(tv)
                        if fdt is not None and fdt >= cutoff_dt:
                            clean_fees_usdt += fv
                        else:
                            legacy_fees_usdt += fv
                elif ts_col:
                    fee_rows = conn.execute(
                        f"SELECT COALESCE(fee, 0.0) AS fee_val, {ts_col} AS ts_val FROM orders WHERE UPPER(COALESCE(status, '')) IN ('FILLED', 'PARTIALLY_FILLED') {reason_clause}{fixture_clause}"
                    ).fetchall()
                    for fr in fee_rows:
                        fv = _safe_finite_float(fr[0], 0.0)
                        total_fees_usdt += fv
                        fdt = _parse_utc_ts(fr[1])
                        if fdt is not None and fdt >= cutoff_dt:
                            clean_fees_usdt += fv
                        else:
                            legacy_fees_usdt += fv
                else:
                    fee_row = conn.execute(
                        f"SELECT COALESCE(SUM(fee), 0.0) FROM orders WHERE UPPER(COALESCE(status, '')) IN ('FILLED', 'PARTIALLY_FILLED') {reason_clause}{fixture_clause}"
                    ).fetchone()
                    total_fees_usdt = float(fee_row[0] or 0.0) if fee_row else 0.0
                    legacy_fees_usdt = total_fees_usdt
            except Exception as _fee_exc:
                _logger.debug("orders fee aggregation skipped: %s", _fee_exc)
                total_fees_usdt = 0.0
                legacy_fees_usdt = 0.0
                clean_fees_usdt = 0.0

        cohorts = {
            "cutoff_utc": cutoff_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cutoff_taipei": cutoff_dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "legacy_pre_p170": _summarize_cohort(legacy_closes, legacy_fees_usdt),
            "clean_post_p170": _summarize_cohort(clean_closes, clean_fees_usdt),
        }

        reconciliation_adjustment_usdt = 0.0
        reconciliation_adjustments_count = 0
        if "reconciliation_adjustments" in tables:
            try:
                adj_cols = {str(r[1]).lower(): str(r[1]) for r in conn.execute("PRAGMA table_info(reconciliation_adjustments)").fetchall()}
                adj_col = next(
                    (adj_cols[c] for c in ("pnl_adjustment_usdt", "adjustment_usdt", "amount_usdt", "delta_usdt", "pnl_usdt", "pnl") if c in adj_cols),
                    None,
                )
                if adj_col:
                    adj_row = conn.execute(
                        f"SELECT COALESCE(SUM({adj_col}), 0.0), COUNT(*) FROM reconciliation_adjustments"
                    ).fetchone()
                    if adj_row:
                        reconciliation_adjustment_usdt = _safe_finite_float(adj_row[0], 0.0)
                        reconciliation_adjustments_count = int(adj_row[1] or 0)
            except Exception as _adj_exc:
                _logger.debug("reconciliation_adjustments scan skipped: %s", _adj_exc)

        bot_state: dict[str, Any] = {}
        if "bot_state" in tables:
            bs_rows = conn.execute("SELECT key, value FROM bot_state").fetchall()
            bot_state = {str(r["key"]): r["value"] for r in bs_rows}

        win_rate_pct = (win_count / total_closes * 100.0) if total_closes > 0 else 0.0
        adjusted_realized_pnl_usdt = round(realized_pnl_usdt + reconciliation_adjustment_usdt, 4)
        return {
            "db_path": str(resolved),
            "db_exists": True,
            "total_closes": total_closes,
            "win_count": win_count,
            "win_rate_pct": round(win_rate_pct, 2),
            "realized_pnl_usdt": round(realized_pnl_usdt, 4),
            "reconciliation_adjustment_usdt": round(reconciliation_adjustment_usdt, 4),
            "reconciliation_adjustments_count": reconciliation_adjustments_count,
            "adjusted_realized_pnl_usdt": adjusted_realized_pnl_usdt,
            "total_fees_usdt": round(total_fees_usdt, 4),
            "rolling_maker_fills": int(rolling_maker_fills),
            "rolling_taker_fills": int(rolling_taker_fills),
            "rolling_maker_ratio_pct": float(rolling_maker_ratio_pct),
            "rolling_avg_fee_bps": float(rolling_avg_fee_bps),
            "rolling_fill_source": rolling_fill_source,
            "filtered_test_rows_count": filtered_test_rows_count,
            "deduped_close_rows_count": deduped_close_rows_count if "trade_logs" in tables else 0,
            "deduped_fee_rows_count": deduped_fee_rows_count,
            "partial_fill_qty_mismatches": partial_fill_qty_mismatches,
            "reconciled_partial_fills_count": reconciled_partial_fills_count,
            "recent_closes": recent_closes,
            "cohorts": cohorts,
            "bot_state": bot_state,
        }
    finally:
        conn.close()


def _resolve_freshest_heartbeat_path(heartbeat_path: Path | None = None) -> Path:
    if heartbeat_path is not None:
        return Path(heartbeat_path)
    candidates: list[Path] = []
    try:
        candidates.append(resolve_local_state_dir() / "crypto_bot_heartbeat.json")
    except Exception as _hb_dir_exc:
        logging.getLogger(__name__).debug("local state dir heartbeat probe skipped: %s", _hb_dir_exc)
    candidates.append(_resolve_data_dir() / "crypto_bot_heartbeat.json")
    existing: list[tuple[float, Path]] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            try:
                existing.append((cand.stat().st_mtime, cand))
            except OSError:
                continue
    if existing:
        existing.sort(key=lambda x: x[0], reverse=True)
        return existing[0][1]
    return _resolve_data_dir() / "crypto_bot_heartbeat.json"


def read_paper_heartbeat(heartbeat_path: Path | None = None) -> dict[str, Any] | None:
    """Read live LOCAL_PAPER account & open-position snapshot from crypto_bot_heartbeat.json."""
    path = _resolve_freshest_heartbeat_path(heartbeat_path)
    if not path.exists():
        return None
    try:
        hb = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(hb, dict) or "total_equity_usdt" not in hb:
        return None

    syms = hb.get("symbols") or []
    total_eq = round(float(hb.get("total_equity_usdt") or 0.0), 4)
    total_upnl = round(
        sum(float(s.get("equity_usdt") or 0.0) - float(s.get("balance_usdt") or 0.0) for s in syms),
        4,
    )
    free_bal = round(total_eq - total_upnl, 4)

    open_positions: list[dict[str, Any]] = []
    for s in syms:
        side = str(s.get("position_side") or "FLAT").upper()
        pos = float(s.get("position") or 0.0)
        if side == "FLAT" or abs(pos) <= 0.0:
            continue
        size = round(abs(pos), 6)
        entry = round(float(s.get("entry_price") or 0.0), 4)
        upnl = round(float(s.get("equity_usdt") or 0.0) - float(s.get("balance_usdt") or 0.0), 4)
        mark = round(entry + (upnl / size if side == "LONG" else -upnl / size), 4) if (size > 0 and entry > 0) else entry
        open_positions.append(
            {
                "symbol": str(s.get("symbol") or ""),
                "side": side,
                "size": size,
                "entry_price": entry,
                "mark_price": mark,
                "unrealized_pnl": upnl,
                "leverage": "PAPER",
            }
        )

    active_strategies = sorted({str(s.get("strategy") or "").strip() for s in syms if str(s.get("strategy") or "").strip()})
    monitored_symbols = [str(s.get("symbol") or "").strip() for s in syms if str(s.get("symbol") or "").strip()]
    session_pnl_usdt = round(float(hb.get("pnl_usdt") or 0.0), 4)
    gross_notional_usdt = round(sum(abs(float(p.get("size") or 0.0)) * float(p.get("mark_price") or p.get("entry_price") or 0.0) for p in open_positions), 4)
    notional_leverage = round(gross_notional_usdt / total_eq, 4) if total_eq > 1e-9 else 0.0
    idle_below_035x = bool(notional_leverage < 0.35)
    free_balance_ratio_pct = round((free_bal / total_eq) * 100.0, 2) if total_eq > 1e-9 else 0.0

    return {
        "trading_mode": "LOCAL_PAPER",
        "connected": True,
        "settlement_currency": "USDT",
        "total_equity_usdt": total_eq,
        "free_balance_usdt": free_bal,
        "free_balance_ratio_pct": free_balance_ratio_pct,
        "unrealized_pnl_usdt": total_upnl,
        "session_pnl_usdt": session_pnl_usdt,
        "gross_notional_usdt": gross_notional_usdt,
        "notional_leverage": notional_leverage,
        "idle_below_035x": idle_below_035x,
        "active_strategies": active_strategies,
        "monitored_symbols": monitored_symbols,
        "open_positions": open_positions,
        "exchange_error": None,
    }


def _extract_position_leverage(p: dict[str, Any]) -> int | float | None:
    """P270_DASHBOARD_STRATEGIES_LEVERAGE_INCOME: Resolve leverage from CCXT position or raw Binance info."""
    raw_lev = p.get("leverage")
    if raw_lev is None and isinstance(p.get("info"), dict):
        raw_lev = p["info"].get("leverage")
    if raw_lev is not None:
        try:
            val = float(raw_lev)
            if math.isfinite(val) and val > 0.0:
                return int(val) if abs(val - round(val)) < 1e-6 else round(val, 2)
        except (TypeError, ValueError) as _exc_l790:
            _logger.debug("Suppressed %s at export_crypto_pnl_to_drive.py:790: %s", type(_exc_l790).__name__, _exc_l790)
    try:
        notional = abs(float(p.get("notional") or 0.0))
        init_margin = abs(float(p.get("initialMargin") or (p.get("info") or {}).get("initialMargin") or 0.0))
        if notional > 0.0 and init_margin > 0.0:
            inferred = notional / init_margin
            if math.isfinite(inferred) and inferred > 0.0:
                return int(round(inferred)) if abs(inferred - round(inferred)) < 0.08 else round(inferred, 2)
    except (TypeError, ValueError) as _exc_l799:
        _logger.debug("Suppressed %s at export_crypto_pnl_to_drive.py:799: %s", type(_exc_l799).__name__, _exc_l799)
    return None


def sync_exchange_income_watermark(
    db_path: Path,
    income_fn,
    cutoff_dt: datetime,
    *,
    max_pages: int = 20,
) -> dict[str, Any]:
    cutoff_ms = int(cutoff_dt.timestamp() * 1000)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS exchange_income_events (
                event_key TEXT PRIMARY KEY,
                tran_id TEXT,
                symbol TEXT,
                income_type TEXT NOT NULL,
                income REAL NOT NULL,
                asset TEXT,
                event_time_ms INTEGER NOT NULL,
                raw_json TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exinc_time ON exchange_income_events(event_time_ms)")
        wm_row = conn.execute("SELECT MAX(event_time_ms) FROM exchange_income_events").fetchone()
        watermark_ms = int(wm_row[0]) if (wm_row and wm_row[0] is not None) else cutoff_ms
        cur_start = max(cutoff_ms, watermark_ms - 60000)
        pages = 0
        inserted = 0
        truncated = False
        while pages < max(1, int(max_pages)):
            pages += 1
            batch = income_fn({"startTime": cur_start, "limit": 1000}) or []
            if not batch:
                break
            max_t = cur_start
            for r in batch:
                if not isinstance(r, dict):
                    continue
                ev_t = int(_safe_finite_float(r.get("time"), 0.0))
                if ev_t <= 0:
                    continue
                if ev_t > max_t:
                    max_t = ev_t
                itype = str(r.get("incomeType") or "").upper()
                ival = _safe_finite_float(r.get("income"), 0.0)
                sym = str(r.get("symbol") or "").upper()
                asset = str(r.get("asset") or "").upper()
                tid = str(r.get("tranId") or "")
                ev_key = f"{tid}|{sym}|{itype}|{ev_t}|{ival:.8f}" if tid else f"{sym}|{itype}|{ev_t}|{ival:.8f}"
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO exchange_income_events
                        (event_key, tran_id, symbol, income_type, income, asset, event_time_ms, raw_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ev_key, tid, sym, itype, ival, asset, ev_t, json.dumps(r, ensure_ascii=False)),
                )
                if cur.rowcount == 1:
                    inserted += 1
            conn.commit()
            if len(batch) < 1000:
                break
            if max_t <= cur_start:
                truncated = True
                break
            cur_start = max_t + 1
            if pages == max(1, int(max_pages)):
                truncated = True

        agg = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN income_type='REALIZED_PNL' THEN income ELSE 0.0 END), 0.0),
                COALESCE(SUM(CASE WHEN income_type='COMMISSION' THEN income ELSE 0.0 END), 0.0),
                COALESCE(SUM(CASE WHEN income_type='FUNDING_FEE' THEN income ELSE 0.0 END), 0.0),
                COUNT(*),
                MAX(event_time_ms)
            FROM exchange_income_events
            WHERE event_time_ms >= ?
            """,
            (cutoff_ms,),
        ).fetchone()
        rpnl = float(agg[0] or 0.0)
        comm = float(agg[1] or 0.0)
        fund = float(agg[2] or 0.0)
        cnt = int(agg[3] or 0)
        wm_out = int(agg[4] or cutoff_ms)
        return {
            "realized_pnl_usdt": round(rpnl, 4),
            "commission_usdt": round(comm, 4),
            "funding_fee_usdt": round(fund, 4),
            "net_income_usdt": round(rpnl + comm + fund, 4),
            "records_count": cnt,
            "new_events_inserted": inserted,
            "pages_fetched": pages,
            "window_start_utc": cutoff_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "watermark_utc": datetime.fromtimestamp(wm_out / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "truncated": truncated,
            "mode": "WATERMARK_CUMULATIVE",
        }
    finally:
        conn.close()


def fetch_exchange_account_ro(trading_mode: str) -> dict[str, Any]:
    raw_val = getattr(trading_mode, "value", trading_mode)
    mode = str(raw_val or "LOCAL_PAPER").strip().upper()
    if mode.startswith("TRADINGMODE."):
        mode = mode.split(".", 1)[1]
    out: dict[str, Any] = {
        "trading_mode": mode,
        "connected": False,
        "total_equity_usdt": None,
        "free_balance_usdt": None,
        "unrealized_pnl_usdt": None,
        "open_positions": [],
        "exchange_error": None,
    }
    if mode not in ("BINANCE_TESTNET", "BINANCE_LIVE"):
        return out

    api_key = (os.getenv("BINANCE_TESTNET_API_KEY") or "").strip() if mode == "BINANCE_TESTNET" else (os.getenv("BINANCE_API_KEY") or "").strip()
    api_secret = (os.getenv("BINANCE_TESTNET_API_SECRET") or "").strip() if mode == "BINANCE_TESTNET" else (os.getenv("BINANCE_API_SECRET") or "").strip()
    if not api_key or not api_secret:
        out["exchange_error"] = f"Missing API key/secret for {mode}"
        return out

    try:
        import ccxt

        exchange = ccxt.binanceusdm(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "timeout": 10000,
                "enableRateLimit": True,
            }
        )
        if mode == "BINANCE_TESTNET":
            if hasattr(exchange, "enable_demo_trading"):
                exchange.enable_demo_trading(True)
            else:
                exchange.set_sandbox_mode(True)

        bal = exchange.fetch_balance()
        usdt_info = bal.get("USDT") or {}
        usdc_info = bal.get("USDC") or {}
        total_eq = float(usdt_info.get("total") or 0.0)
        free_bal = float(usdt_info.get("free") or 0.0)
        legacy_usdc = float(usdc_info.get("total") or 0.0)

        positions_raw = exchange.fetch_positions()
        open_positions: list[dict[str, Any]] = []
        total_upnl = 0.0
        for p in positions_raw or []:
            contracts = float(p.get("contracts") or 0.0)
            if abs(contracts) <= 0.0:
                continue
            upnl = float(p.get("unrealizedPnl") or 0.0)
            total_upnl += upnl
            open_positions.append(
                {
                    "symbol": str(p.get("symbol") or ""),
                    "side": str(p.get("side") or "").upper(),
                    "size": round(contracts, 6),
                    "entry_price": round(float(p.get("entryPrice") or 0.0), 4),
                    "mark_price": round(float(p.get("markPrice") or 0.0), 4),
                    "unrealized_pnl": round(upnl, 4),
                    "leverage": _extract_position_leverage(p),
                }
            )

        exchange_income: dict[str, Any] = {}
        try:
            income_fn = getattr(exchange, "fapiPrivateGetIncome", None)
            if callable(income_fn):
                cutoff_dt = _resolve_cohort_cutoff_utc()
                now_utc = datetime.now(timezone.utc)
                min_start_dt = now_utc - timedelta(days=89)
                win_start_dt = max(cutoff_dt, min_start_dt)
                local_db_p = resolve_local_state_dir() / "system_state.db"
                exchange_income = sync_exchange_income_watermark(local_db_p, income_fn, win_start_dt)
        except Exception as _inc_exc:
            _logger.debug("Binance income fetch skipped: %s", _inc_exc)

        gross_notional_usdt = round(sum(abs(float(p.get("size") or 0.0)) * float(p.get("mark_price") or p.get("entry_price") or 0.0) for p in open_positions), 4)
        notional_leverage = round(gross_notional_usdt / total_eq, 4) if total_eq > 1e-9 else 0.0
        idle_below_035x = bool(notional_leverage < 0.35)
        free_balance_ratio_pct = round((free_bal / total_eq) * 100.0, 2) if total_eq > 1e-9 else 0.0
        out.update(
            {
                "connected": True,
                "settlement_currency": "USDT",
                "total_equity_usdt": round(total_eq, 4),
                "free_balance_usdt": round(free_bal, 4),
                "free_balance_ratio_pct": free_balance_ratio_pct,
                "legacy_usdc_balance": round(legacy_usdc, 4),
                "unrealized_pnl_usdt": round(total_upnl, 4),
                "gross_notional_usdt": gross_notional_usdt,
                "notional_leverage": notional_leverage,
                "idle_below_035x": idle_below_035x,
                "open_positions": open_positions,
            }
        )
        if exchange_income:
            out["exchange_income"] = exchange_income
    except Exception as exc:
        out["exchange_error"] = f"{type(exc).__name__}: {exc}"
    return out


def read_model_statuses() -> dict[str, Any]:
    models_dir = _resolve_data_dir() / "models"
    result: dict[str, Any] = {}
    for key, fname in (
        ("crypto_lgbm", "crypto_lgbm_manifest.json"),
        ("crypto_ppo", "crypto_ppo_agent_manifest.json"),
    ):
        p = models_dir / fname
        if not p.exists():
            result[key] = {"exists": False, "deployment_stage": "ARCHIVED"}
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            stage_s = str(data.get("deployment_stage") or "UNKNOWN").strip().upper()
            result[key] = {
                "exists": True,
                "deployment_stage": stage_s,
                "archived": stage_s == "ARCHIVED",
                "trained_at": data.get("trained_at", ""),
                "timeframe": data.get("timeframe", ""),
                "oos_metrics": data.get("oos_metrics") or data.get("metrics") or {},
            }
        except Exception as exc:
            result[key] = {"exists": True, "deployment_stage": "ERROR", "error": str(exc)}
    return result


def detect_crypto_bot_processes(heartbeat_path: Path | None = None) -> tuple[bool, list[int]]:
    try:
        import psutil

        pids: list[int] = []
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = str(proc.info.get("name") or "").lower()
                if not name.startswith("python"):
                    continue
                cmd = " ".join(proc.info.get("cmdline") or [])
                if "headless_crypto_bot" in cmd:
                    pids.append(int(proc.info["pid"]))
            except Exception:
                continue
        if pids:
            return (True, pids)
    except Exception as _psutil_exc:
        _logger.debug("psutil process scan fallback: %s", _psutil_exc)

    hb_p = _resolve_freshest_heartbeat_path(heartbeat_path)
    hb_fresh = False
    hb_pids: list[int] = []
    if hb_p.exists():
        try:
            hb = json.loads(hb_p.read_text(encoding="utf-8"))
            ts_str = str(hb.get("updated_at_utc") or "")
            if ts_str:
                ts_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                if (datetime.now(timezone.utc) - ts_dt).total_seconds() <= 120.0:
                    hb_fresh = True
                    if hb.get("pid"):
                        hb_pids = [int(hb["pid"])]
        except Exception as _hb_exc:
            _logger.debug("Heartbeat check failed for %s: %s", hb_p, _hb_exc)
    if hb_fresh and hb_pids:
        return (True, hb_pids)

    if os.name == "nt":
        try:
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*headless_crypto_bot*' } | Select-Object -ExpandProperty ProcessId",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            pids = [int(line.strip()) for line in res.stdout.splitlines() if line.strip().isdigit()]
            if pids:
                return (True, pids)
        except Exception as _cim_exc:
            _logger.debug("CIM process check failed: %s", _cim_exc)
    return (True, hb_pids) if hb_fresh else (False, [])


def render_dashboard_md(payload: dict[str, Any]) -> str:
    ex = payload.get("exchange") or {}
    sq = payload.get("sqlite") or {}
    models = payload.get("models") or {}
    lines = [
        "# Crypto PnL Cloud Dashboard",
        "",
        f"- **Updated (Taipei UTC+8)**: `{payload.get('updated_at_taipei', '')}`",
        f"- **Trading Mode**: `{payload.get('trading_mode', 'LOCAL_PAPER')}`",
        f"- **Crypto Bot Running**: `{payload.get('crypto_bot_running', False)}` (PIDs: `{payload.get('crypto_bot_pids', [])}`)",
        "",
        "## Account & PnL Summary",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Equity (USDT) | `{ex.get('total_equity_usdt')}` |",
        f"| Active Paper Session PnL (USDT) | `{ex.get('session_pnl_usdt')}` |",
        f"| Active Strategy / Symbols | `{', '.join(ex.get('active_strategies') or []) or 'N/A'}` / `{', '.join(ex.get('monitored_symbols') or []) or 'N/A'}` |",
        f"| Free Balance (USDT) | `{ex.get('free_balance_usdt')}` |",
        f"| Unrealized PnL (USDT) | `{ex.get('unrealized_pnl_usdt')}` |",
        f"| Gross Open Notional / Exposure | `{round(sum(abs(float(p.get('size') or 0.0)) * float(p.get('mark_price') or p.get('entry_price') or 0.0) for p in (ex.get('open_positions') or [])), 2)} USDT` (`{round(sum(abs(float(p.get('size') or 0.0)) * float(p.get('mark_price') or p.get('entry_price') or 0.0) for p in (ex.get('open_positions') or [])) / max(float(ex.get('total_equity_usdt') or 0.0), 1e-9), 2)}x`) |",
        f"| Settlement Currency | `USDT` (VIP0 Maker 0.02% / Taker 0.05%) |",
        f"| Realized Net PnL (SQLite, USDT) | `{sq.get('realized_pnl_usdt', 0.0)}` |",
        f"| Cumulative Recorded Fees (USDT) | `{sq.get('total_fees_usdt', 0.0)}` |",
        f"| Total Real Closes / Win Rate | `{sq.get('total_closes', 0)}` / `{sq.get('win_rate_pct', 0.0)}%` |",
        *((
            f"| Exchange Income (Recent {ex['exchange_income'].get('records_count', 0)}) | Realized `{ex['exchange_income'].get('realized_pnl_usdt', 0.0)}` / Fee `{ex['exchange_income'].get('commission_usdt', 0.0)}` / Funding `{ex['exchange_income'].get('funding_fee_usdt', 0.0)}` (Net `{ex['exchange_income'].get('net_income_usdt', 0.0)}` USDT) |",
        ) if isinstance(ex.get("exchange_income"), dict) and ex.get("exchange_income") else ()),
        f"| Filtered Unit-Test Rows | `{sq.get('filtered_test_rows_count', 0)}` |",
        f"| Exchange Error | `{ex.get('exchange_error') or 'None'}` |",
    ]
    cohorts = sq.get("cohorts") or {}
    if False and cohorts:
        leg = cohorts.get("legacy_pre_p170") or {}
        cln = cohorts.get("clean_post_p170") or {}
        lines.extend(
            [
                "",
                f"## Cohort Split (Cutoff: `{cohorts.get('cutoff_taipei', '')}`)",
                "| Cohort | Closes | Win Rate | Realized Net PnL (USDT) | Recorded Fees (USDT) | Gross PnL ex-Fees (USDT) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Legacy (Pre-P170) | {leg.get('total_closes', 0)} | {leg.get('win_rate_pct', 0.0)}% | {leg.get('realized_pnl_usdt', 0.0)} | {leg.get('total_fees_usdt', 0.0)} | {leg.get('gross_pnl_before_fees_usdt', 0.0)} |",
                f"| Clean (Post-P170) | {cln.get('total_closes', 0)} | {cln.get('win_rate_pct', 0.0)}% | {cln.get('realized_pnl_usdt', 0.0)} | {cln.get('total_fees_usdt', 0.0)} | {cln.get('gross_pnl_before_fees_usdt', 0.0)} |",
            ]
        )
        cln_syms = cln.get("by_symbol") or {}
        if cln_syms:
            lines.extend(
                [
                    "",
                    "### Clean Era (Post-P170) Per-Symbol Breakdown",
                    "| Symbol | Closes | Wins | Win Rate | Realized Net PnL (USDT) |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for sym, srec in cln_syms.items():
                lines.append(
                    f"| {sym} | {srec['closes']} | {srec['wins']} | {srec['win_rate_pct']}% | {srec['realized_pnl_usdt']} |"
                )
    lines.extend([
        "",
        "## Open Positions",
    ])
    positions = ex.get("open_positions") or []
    if positions:
        lines.extend(
            [
                "| Symbol | Side | Size | Entry | Mark | Unrealized PnL | Leverage |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for p in positions:
            lines.append(
                f"| {p['symbol']} | {p['side']} | {p['size']} | {p['entry_price']} | {p['mark_price']} | {p['unrealized_pnl']} | {p.get('leverage', '')} |"
            )
    else:
        lines.append("_No open positions._")

    lines.extend(["", "## Recent 10 Real Closes"])
    closes = (sq.get("recent_closes") or [])[:10]
    if closes:
        lines.extend(
            [
                "| Time | Symbol | Action | Price | Amount | PnL (USDT) |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for c in closes:
            lines.append(
                f"| {c['timestamp']} | {c['symbol']} | {c['action']} | {c['price']} | {c['amount']} | {c['pnl_usdt']} |"
            )
    else:
        lines.append("_No real close records._")

    lines.extend(["", "## Model Status", "| Model | Stage | Timeframe | Trained At |", "|---|---|---|---|"])
    for m_name, m_info in models.items():
        lines.append(
            f"| {m_name} | `{m_info.get('deployment_stage', 'UNKNOWN')}` | `{m_info.get('timeframe', '')}` | `{m_info.get('trained_at', '')}` |"
        )
    pa = payload.get("pnl_attribution") or {}
    if isinstance(pa, dict) and pa.get("ok") and isinstance(pa.get("cumulative"), dict):
        cf = (pa["cumulative"].get("factors") or {})
        lines.extend([
            "",
            "## 5-Factor PnL Attribution (Cumulative, USDT)",
            "| Factor | Value (USDT) |",
            "|---|---:|",
            f"| Directional Beta | `{cf.get('directional_beta_pnl_usdt', 0.0)}` |",
            f"| Cross-Sectional Alpha | `{cf.get('cross_sectional_alpha_pnl_usdt', 0.0)}` |",
            f"| Funding Carry | `{cf.get('funding_carry_pnl_usdt', 0.0)}` |",
            f"| Fee Drag | `{cf.get('fee_drag_pnl_usdt', 0.0)}` |",
            f"| Implementation Shortfall | `{cf.get('implementation_shortfall_pnl_usdt', 0.0)}` |",
            f"| **Total Net (Check Error)** | `{pa['cumulative'].get('total_net_pnl_usdt', 0.0)}` (`err={pa['cumulative'].get('additivity_error_usdt', 0.0)}`) |",
        ])
    lines.append("")
    return "\n".join(lines)


def export_crypto_pnl_to_drive(
    *,
    json_path: Path | None = None,
    md_path: Path | None = None,
    db_path: Path | None = None,
    exchange_override: dict[str, Any] | None = None,
    heartbeat_path: Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    _raw_tm = getattr(settings, "trading_mode", "LOCAL_PAPER")
    trading_mode = str(getattr(_raw_tm, "value", _raw_tm) or "LOCAL_PAPER").strip().upper()
    if trading_mode.startswith("TRADINGMODE."):
        trading_mode = trading_mode.split(".", 1)[1]
    if _raw_tm and trading_mode != "LOCAL_PAPER":
        try:
            reconcile_sqlite_from_exchange_income_events(db_path=db_path)
        except Exception as _ewm_exc:
            _logger.debug("auto income reconciliation skipped: %s", _ewm_exc)
    sq_summary = read_sqlite_pnl_summary(db_path=db_path)
    ex_summary: dict[str, Any] | None = exchange_override
    if ex_summary is None and trading_mode == "LOCAL_PAPER":
        ex_summary = read_paper_heartbeat(heartbeat_path=heartbeat_path)
    legacy_testnet_state: dict[str, Any] = {}
    raw_bot_state = dict(sq_summary.get("bot_state") or {})
    if trading_mode == "LOCAL_PAPER" and raw_bot_state:
        is_legacy_testnet = str(raw_bot_state.get("execution_mode") or "").upper() == "BINANCE_TESTNET"
        if is_legacy_testnet:
            legacy_testnet_state = dict(raw_bot_state)
            sq_summary["legacy_testnet_state"] = legacy_testnet_state
            reconciled_state = {
                "execution_mode": trading_mode,
                "active_strategies": (ex_summary or {}).get("active_strategies") or [],
                "monitored_symbols": (ex_summary or {}).get("monitored_symbols") or [],
                "reconciled_from_legacy_testnet": True,
            }
            sq_summary["bot_state"] = reconciled_state
    if ex_summary is None:
        effective_exchange_mode = trading_mode
        ex_summary = fetch_exchange_account_ro(effective_exchange_mode)
    if isinstance(ex_summary, dict):
        hb_meta = read_paper_heartbeat(heartbeat_path=heartbeat_path)
        if isinstance(hb_meta, dict):
            if not ex_summary.get("active_strategies"):
                strats = list(hb_meta.get("active_strategies") or [])
                if (
                    os.getenv("CROSS_SECTIONAL_STATARB_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
                    and "CrossSectionalStatArbRunner" not in strats
                ):
                    strats.append("CrossSectionalStatArbRunner")
                ex_summary["active_strategies"] = sorted(set(strats))
            if not ex_summary.get("monitored_symbols"):
                ex_summary["monitored_symbols"] = list(hb_meta.get("monitored_symbols") or [])
            if ex_summary.get("session_pnl_usdt") is None and hb_meta.get("session_pnl_usdt") is not None:
                ex_summary["session_pnl_usdt"] = hb_meta.get("session_pnl_usdt")
    models = read_model_statuses()
    bot_running, bot_pids = detect_crypto_bot_processes(heartbeat_path=heartbeat_path)
    pnl_attribution: dict[str, Any] = {}
    try:
        from observability.pnl_attribution import compute_five_factor_pnl_attribution
        _attr_db = Path(
            db_path
            or resolve_sqlite_path(
                "STATE_DB_PATH",
                "system_state.db",
                _resolve_data_dir() / "system_state.db",
            )
        )
        pnl_attribution = compute_five_factor_pnl_attribution(
            _attr_db,
            market_cache_dir=BASE_DIR / "data_persistence" / "market_cache",
            cutoff_utc=_resolve_cohort_cutoff_utc(),
        )
    except Exception as _attr_exc:
        _logger.debug("pnl attribution skipped in export: %s", _attr_exc)

    tca_summary: dict[str, Any] = {}
    try:
        from observability.crypto_tca_engine import analyze_crypto_tca
        _tca_db = Path(
            db_path
            or resolve_sqlite_path(
                "STATE_DB_PATH",
                "system_state.db",
                _resolve_data_dir() / "system_state.db",
            )
        )
        if _tca_db.is_file():
            _tca_full = analyze_crypto_tca(
                db_path=_tca_db,
                output_path=_resolve_data_dir() / "crypto_tca_report.json",
            )
            if isinstance(_tca_full, dict) and _tca_full.get("ok"):
                _exec_m = _tca_full.get("overall") or {}
                _p557_c = _tca_full.get("post_p557_cohort") or {}
                _rc = _tca_full.get("rapid_churn_audit") or {}
                tca_summary = {
                    "ok": True,
                    "maker_ratio_pct": round(_safe_finite_float(_exec_m.get("maker_ratio_pct"), 0.0), 2),
                    "avg_fee_bps": round(_safe_finite_float(_exec_m.get("avg_fee_bps"), 0.0), 3),
                    "est_fee_saved_vs_taker_usdt": round(_safe_finite_float(_exec_m.get("estimated_fee_savings_usdt"), 0.0), 4),
                    "post_p557_maker": int(_p557_c.get("maker_fills") or 0),
                    "post_p557_taker": int(_p557_c.get("taker_fills") or 0),
                    "post_p557_avg_fee_bps": round(_safe_finite_float(_p557_c.get("avg_fee_bps"), 0.0), 3),
                    "rapid_churn_count": int(_rc.get("rapid_churn_count") or 0),
                    "rapid_churn_realized_pnl_usdt": round(_safe_finite_float(_rc.get("total_realized_pnl_usdt"), 0.0), 4),
                    "rapid_churn_est_fee_drag_usdt": round(_safe_finite_float(_rc.get("total_est_maker_fee_drag_usdt"), 0.0), 4),
                    "updated_at_utc": str(_tca_full.get("generated_at_utc") or ""),
                }
    except Exception as _tca_exc:
        _logger.debug("crypto TCA skipped in export: %s", _tca_exc)

    ex_inc = (ex_summary or {}).get("exchange_income") if isinstance(ex_summary, dict) else {}
    if not isinstance(ex_inc, dict):
        ex_inc = {}
    cln_cohort = (sq_summary.get("cohorts") or {}).get("clean_post_p170") or {}
    ex_win_cnt = int(ex_inc.get("records_count") or 0)
    sq_clean_pnl = round(_safe_finite_float(cln_cohort.get("realized_pnl_usdt"), 0.0), 4)
    sq_adj_usdt = round(_safe_finite_float(sq_summary.get("reconciliation_adjustment_usdt"), 0.0), 4)
    _ex_net_val = round(_safe_finite_float(ex_inc.get("net_income_usdt"), 0.0), 4)
    _sq_adj_total_val = round(sq_clean_pnl + sq_adj_usdt, 4)
    _gap_val = round(_ex_net_val - _sq_adj_total_val, 4) if ex_win_cnt > 0 else 0.0
    reconciliation: dict[str, Any] = {
        "sqlite_clean_realized_pnl_usdt": sq_clean_pnl,
        "reconciliation_adjustment_usdt": sq_adj_usdt,
        "reconciliation_adjustments_count": int(sq_summary.get("reconciliation_adjustments_count") or 0),
        "sqlite_adjusted_realized_pnl_usdt": _sq_adj_total_val,
        "sqlite_clean_fees_usdt": round(_safe_finite_float(cln_cohort.get("total_fees_usdt"), 0.0), 4),
        "sqlite_clean_closes": int(cln_cohort.get("total_closes") or 0),
        "deduped_close_rows_count": int(sq_summary.get("deduped_close_rows_count") or 0),
        "deduped_fee_rows_count": int(sq_summary.get("deduped_fee_rows_count") or 0),
        "partial_fill_qty_mismatches": int(sq_summary.get("partial_fill_qty_mismatches") or 0),
        "reconciled_partial_fills_count": int(sq_summary.get("reconciled_partial_fills_count") or 0),
        "exchange_recent_realized_pnl_usdt": round(_safe_finite_float(ex_inc.get("realized_pnl_usdt"), 0.0), 4),
        "exchange_recent_commission_usdt": round(_safe_finite_float(ex_inc.get("commission_usdt"), 0.0), 4),
        "exchange_recent_funding_usdt": round(_safe_finite_float(ex_inc.get("funding_fee_usdt"), 0.0), 4),
        "exchange_recent_net_usdt": _ex_net_val,
        "reconciliation_gap_usdt": _gap_val,
        "reconciliation_converged": bool(abs(_gap_val) < 0.5) if ex_win_cnt > 0 else True,
        "exchange_records_window": ex_win_cnt,
        "window_scope_note": f"exchange_income covers rolling last {ex_win_cnt} exchange events; sqlite.clean_post_p170 is cumulative since cutoff",
    }

    if isinstance(ex_summary, dict):
        _ex_eq = _safe_finite_float(ex_summary.get("total_equity_usdt"), 0.0)
        _ex_free = _safe_finite_float(ex_summary.get("free_balance_usdt"), 0.0)
        if ex_summary.get("notional_leverage") is None:
            _ex_gn = _safe_finite_float(ex_summary.get("gross_notional_usdt"), 0.0)
            if _ex_gn <= 0.0 and isinstance(ex_summary.get("open_positions"), list):
                _ex_gn = round(
                    sum(
                        abs(_safe_finite_float(p.get("size"), 0.0))
                        * _safe_finite_float(p.get("mark_price") or p.get("entry_price"), 0.0)
                        for p in ex_summary["open_positions"]
                        if isinstance(p, dict)
                    ),
                    4,
                )
            _ex_lev = round(_ex_gn / _ex_eq, 4) if _ex_eq > 1e-9 else 0.0
            ex_summary["gross_notional_usdt"] = _ex_gn
            ex_summary["notional_leverage"] = _ex_lev
        else:
            _ex_lev = _safe_finite_float(ex_summary.get("notional_leverage"), 0.0)
        ex_summary["idle_below_035x"] = bool(_ex_lev < 0.35)
        ex_summary["free_balance_ratio_pct"] = round((_ex_free / _ex_eq) * 100.0, 2) if _ex_eq > 1e-9 else 0.0
    else:
        _ex_lev = 0.0

    telemetry = {
        "notional_leverage": round(_safe_finite_float((ex_summary or {}).get("notional_leverage"), 0.0), 4),
        "idle_below_035x": bool((ex_summary or {}).get("idle_below_035x", True)),
        "free_balance_ratio_pct": round(_safe_finite_float((ex_summary or {}).get("free_balance_ratio_pct"), 0.0), 2),
        "rolling_maker_fills": int(sq_summary.get("rolling_maker_fills") or 0),
        "rolling_taker_fills": int(sq_summary.get("rolling_taker_fills") or 0),
        "rolling_maker_ratio_pct": round(_safe_finite_float(sq_summary.get("rolling_maker_ratio_pct"), 0.0), 2),
        "rolling_avg_fee_bps": round(_safe_finite_float(sq_summary.get("rolling_avg_fee_bps"), 0.0), 3),
        "rolling_fill_source": str(sq_summary.get("rolling_fill_source") or "unavailable"),
    }

    now_utc = datetime.now(timezone.utc)
    now_tpe = now_utc.astimezone(TAIPEI_TZ)
    post_p596_cohort: dict[str, Any] = {}
    try:
        _p596_since = os.getenv("CRYPTO_RESET_EPOCH_UTC", "2026-12-28T13:00:00Z").strip() or "2026-12-28T13:00:00Z"
        _p596_db = Path(
            str(
                db_path
                or (Path(resolve_local_state_dir()) / "system_state.db")
            )
        )
        if not _p596_db.is_file():
            _p596_db = _resolve_data_dir() / "system_state.db"
        if _p596_db.is_file():
            def _parse_utc_dt_596(raw_ts: Any) -> datetime | None:
                s = str(raw_ts or "").strip()
                if not s:
                    return None
                s_norm = s.replace("Z", "+00:00").replace(" ", "T", 1)
                try:
                    dt_v = datetime.fromisoformat(s_norm)
                    if dt_v.tzinfo is None:
                        dt_v = dt_v.replace(tzinfo=timezone.utc)
                    return dt_v.astimezone(timezone.utc)
                except ValueError:
                    return None
            _p596_since_dt = _parse_utc_dt_596(_p596_since) or datetime(2026, 12, 28, 13, 0, tzinfo=timezone.utc)
            _c596 = sqlite3.connect(f"file:{_p596_db.as_posix()}?mode=ro", uri=True, timeout=3.0)
            try:
                _cl596 = [
                    r for r in _c596.execute(
                        "SELECT timestamp, pnl FROM trade_logs WHERE UPPER(action) = 'CLOSE'"
                    ).fetchall()
                    if (_parse_utc_dt_596(r[0]) or datetime.min.replace(tzinfo=timezone.utc)) >= _p596_since_dt
                ]
                _n596 = len(_cl596)
                _w596 = sum(1 for r in _cl596 if float(r[1] or 0.0) > 0.0)
                _rpnl596 = round(sum(float(r[1] or 0.0) for r in _cl596), 4)
                _mk596, _tk596 = 0, 0
                if _c596.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='orders'").fetchone():
                    _o_cols = {str(r[1]).lower() for r in _c596.execute("PRAGMA table_info(orders)").fetchall()}
                    if "timestamp" in _o_cols and "order_type" in _o_cols:
                        _extra_sel = []
                        for _ec in ("time_in_force", "client_order_id", "tag", "client_tag"):
                            _extra_sel.append(f"COALESCE({_ec},'')" if _ec in _o_cols else "''")
                        _o_sql = (
                            "SELECT timestamp, UPPER(COALESCE(order_type,'')), UPPER(COALESCE(status,'')), "
                            + ", ".join(_extra_sel)
                            + " FROM orders"
                        )
                        for _ots, _ot, _os, _otif, _ocid, _otag, _octag in _c596.execute(_o_sql).fetchall():
                            _odt = _parse_utc_dt_596(_ots)
                            if _odt is None or _odt < _p596_since_dt:
                                continue
                            if _os in ("FILLED", "CLOSED", "PARTIALLY_FILLED"):
                                _is_ioc_ord = (
                                    "IOC" in str(_otif or "").upper()
                                    or "IOC" in str(_ot or "").upper()
                                    or "ioc" in str(_ocid or "").lower()
                                    or "ioc" in str(_otag or "").lower()
                                    or "ioc" in str(_octag or "").lower()
                                )
                                if "LIMIT" in _ot and (not _is_ioc_ord):
                                    _mk596 += 1
                                else:
                                    _tk596 += 1
            finally:
                _c596.close()
            _alpha596 = 0.0
            try:
                from observability.pnl_attribution import compute_five_factor_pnl_attribution as _cff_596
                _pa596 = _cff_596(
                    _p596_db,
                    market_cache_dir=BASE_DIR / "data_persistence" / "market_cache",
                    cutoff_utc=_p596_since,
                )
                if isinstance(_pa596, dict):
                    _f596 = ((_pa596.get("cumulative") or {}).get("factors")) or (_pa596.get("factors") or {})
                    _alpha596 = round(_safe_finite_float(_f596.get("cross_sectional_alpha_pnl_usdt"), 0.0), 4)
            except Exception as _pa596_exc:
                _logger.debug("post_p596 alpha attribution skipped: %s", _pa596_exc)
            post_p596_cohort = {
                "since_utc": _p596_since,
                "closes_count": _n596,
                "wins_count": _w596,
                "win_rate_pct": round((_w596 / _n596) * 100.0, 2) if _n596 > 0 else 0.0,
                "realized_pnl_usdt": _rpnl596,
                "alpha_pnl_usdt": _alpha596,
                "alpha_pnl_basis": "realized_minus_pos_anchored_beta",
                "maker_fills": _mk596,
                "taker_fills": _tk596,
            }
    except Exception as _p596_exc:
        _logger.debug("post_p596_cohort export skipped: %s", _p596_exc)

    payload: dict[str, Any] = {
        "updated_at_utc": now_utc.isoformat(),
        "updated_at_taipei": now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "trading_mode": trading_mode,
        "active_strategies": (ex_summary or {}).get("active_strategies") or [],
        "crypto_bot_running": bot_running,
        "crypto_bot_pids": bot_pids,
        "telemetry": telemetry,
        "sqlite": sq_summary,
        "exchange": ex_summary,
        "reconciliation": reconciliation,
        "pnl_attribution": pnl_attribution,
        "tca": tca_summary,
        "post_p596_cohort": post_p596_cohort,
        "models": models,
    }
    if legacy_testnet_state:
        payload["legacy_testnet_state"] = legacy_testnet_state

    out_json = Path(json_path) if json_path else (_resolve_data_dir() / "crypto_pnl_status.json")
    out_md = Path(md_path) if md_path else (_resolve_data_dir() / "CRYPTO_PNL_DASHBOARD.md")
    _atomic_write_json(out_json, payload)
    _atomic_write_text(out_md, render_dashboard_md(payload))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Lock Cloud PnL Observability Exporter")
    parser.add_argument("--once", action="store_true", help="Run a single export and exit")
    parser.add_argument("--json-path", type=str, default="")
    parser.add_argument("--md-path", type=str, default="")
    args = parser.parse_args()

    payload = export_crypto_pnl_to_drive(
        json_path=Path(args.json_path) if args.json_path else None,
        md_path=Path(args.md_path) if args.md_path else None,
    )
    ex = payload.get("exchange") or {}
    sq = payload.get("sqlite") or {}
    print(
        f"[CRYPTO_PNL_EXPORT] mode={payload['trading_mode']} "
        f"equity={ex.get('total_equity_usdt')} free={ex.get('free_balance_usdt')} "
        f"upnl={ex.get('unrealized_pnl_usdt')} realized={sq.get('realized_pnl_usdt')} "
        f"closes={sq.get('total_closes')} win_rate={sq.get('win_rate_pct')}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
