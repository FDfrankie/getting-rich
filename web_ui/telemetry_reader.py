"""SQLite persistence & trading/Taiwan-stock telemetry reader mixin for QuantAppContext."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from crypto_trading.exchange_normalizer import normalize_binance_balance, normalize_remote_positions
from crypto_trading.paper_broker import MarketDataService, PaperBroker
from crypto_trading.runtime_context import ConnectionState, RuntimeTradingContext
from crypto_trading.settings import TradingMode
from crypto_trading.trading_snapshot import (
    AccountSnapshot,
    ConnectionSnapshot,
    MarketSnapshot,
    ReconciliationSnapshot,
    RiskSnapshot,
    TradingSnapshot,
)
from data_persistence.state_paths import is_cloud_synced_path, resolve_sqlite_path
from quant_core.db import open_managed_connection
from quant_core.settings import get_env
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

_logger = logging.getLogger(__name__)
try:
    from zoneinfo import ZoneInfo
    _TAIPEI_TZ = ZoneInfo("Asia/Taipei")
except Exception:
    _TAIPEI_TZ = timezone(timedelta(hours=8))


def _now_taipei() -> datetime:
    return datetime.now(_TAIPEI_TZ)


def _safe_finite_float(val: Any) -> float | None:
    _p381_marker = "P381_TELEMETRY_READER_FINITE_GUARD"
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_finite_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return d if d.is_finite() else None


def _resolve_state_db_path() -> str:
    srv = sys.modules.get("web_ui.server")
    if srv is not None and getattr(srv, "STATE_DB_PATH", None):
        return str(getattr(srv, "STATE_DB_PATH"))
    env_db = get_env("STATE_DB_PATH", "")
    if env_db:
        return env_db
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_data_dir = get_env("DATA_DIR", "")
    data_dir = env_data_dir or os.path.join(base_dir, "data_persistence")
    if env_data_dir and not is_cloud_synced_path(env_data_dir):
        return os.path.join(data_dir, "system_state.db")
    from data_persistence.state_paths import resolve_canonical_system_state_db
    return str(resolve_canonical_system_state_db(os.path.join(data_dir, "system_state.db")))


class TelemetryReaderMixin:
    """Persistence initialization, state loading, telemetry snapshots, and market caches."""

    def _init_persistence(self):
        """初始化日誌與部位持久化資料庫"""
        try:
            with closing(open_managed_connection(_resolve_state_db_path())) as conn:
                cur = conn.cursor()
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS bot_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        message TEXT NOT NULL
                    )
                """)
                ensure_schema_from_ddl(cur.connection, '\n                CREATE TABLE IF NOT EXISTS bot_logs (\n                    id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    timestamp TEXT NOT NULL,\n                    message TEXT NOT NULL\n                )\n            ')
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS bot_state (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                    )
                """)
                ensure_schema_from_ddl(cur.connection, "\n                CREATE TABLE IF NOT EXISTS bot_state (\n                    key TEXT PRIMARY KEY,\n                    value TEXT NOT NULL,\n                    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))\n                )\n            ")
                conn.commit()
        except Exception as e:
            _logger.debug("init state db skipped: %s", e)

    def _load_persisted_state(self):
        """從磁碟載入歷史日誌與最後狀態"""
        try:
            with closing(open_managed_connection(_resolve_state_db_path())) as conn:
                cur = conn.cursor()
                cur.execute("SELECT timestamp, message FROM bot_logs ORDER BY id DESC LIMIT 50")
                rows = cur.fetchall()
                if rows:
                    self.bot_logs = [f"[{r[0]}] {r[1]}" for r in reversed(rows)]
                else:
                    self.bot_logs = [f"[{_now_taipei().strftime('%H:%M:%S')}] 系統常駐核心已就緒，雲端背景運算常駐啟動。"]

                cur.execute("SELECT key, value FROM bot_state")
                for k, v in cur.fetchall():
                    if k == "bot_strategy_name":
                        self.bot_strategy_name = v
                    elif k == "execution_mode":
                        self.execution_mode = v
                    elif k == "position":
                        p_val = _safe_finite_float(v)
                        if p_val is not None:
                            self.active_bot.position = p_val
                    elif k == "balance_usdt":
                        b_val = _safe_finite_float(v)
                        if b_val is None:
                            continue
                        self.active_bot.balance_usdt = b_val
                        rm = getattr(self.active_bot, "risk_manager", None)
                        if rm is not None and b_val > 0:
                            if hasattr(rm, "reanchor_capital"):
                                rm.reanchor_capital(b_val)
                            else:
                                rm.initial_capital = b_val
                                rm.peak_capital = b_val
                                rm.current_capital = b_val
                                rm.is_halted = False
        except Exception as e:
            _logger.debug("load persisted state skipped: %s", e)

    def get_taiwan_market_analysis(self, force_refresh: bool = False) -> dict[str, Any]:
        """
        獲取大盤多空結構計算結果，實施 60 秒快取保護並強制與報告共用同一份結果
        """
        now = time.time()
        with self._state_lock:
            if not force_refresh and self.last_taiwan_market and (now - self.last_taiwan_calc_time < 60):
                return self.last_taiwan_market

        res = self.market_analyzer.analyze()
        with self._state_lock:
            self.last_taiwan_market = res
            self.last_taiwan_calc_time = time.time()
        return res

    def get_taiwan_screener_detailed(self, force_refresh: bool = False) -> dict[str, Any]:
        """
        獲取台股選股詳細清單 (含選股透明度與空頭避險閉環)
        """
        now = time.time()
        with self._state_lock:
            last_ts = getattr(self, "last_taiwan_screener_calc_time", 0.0)
            if not force_refresh and self.last_taiwan_screener_detailed and (now - last_ts < 60):
                return self.last_taiwan_screener_detailed

        detailed = self.stock_screener.run_screener_detailed()
        with self._state_lock:
            self.last_taiwan_screener_detailed = detailed
            self.last_taiwan_screener_calc_time = time.time()
        return detailed

    def _parse_recon_snapshot(self, now: datetime) -> ReconciliationSnapshot:
        recon_svc = getattr(self, "reconciliation_service", None)
        if recon_svc is None or not callable(getattr(recon_svc, "get_latest_result", None)):
            return ReconciliationSnapshot("NEVER_RUN", 0, None)
        latest_rec = recon_svc.get_latest_result()
        if not isinstance(latest_rec, dict):
            return ReconciliationSnapshot("NEVER_RUN", 0, None)
        raw_ts = latest_rec.get("completed_at")
        comp_at: datetime | None = None
        if isinstance(raw_ts, datetime):
            comp_at = raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
        elif isinstance(raw_ts, str):
            try:
                parsed = datetime.fromisoformat(raw_ts)
                comp_at = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            except Exception:
                comp_at = None
        if comp_at is None:
            return ReconciliationSnapshot("NEVER_RUN", 0, None)
        _p401_recon_guard = "P401_TELEMETRY_RECON_AND_TESTNET_GUARD"
        age = (now - comp_at).total_seconds()
        raw_disc = _safe_finite_float(latest_rec.get("discrepancy_count"))
        disc = max(0, int(raw_disc)) if raw_disc is not None else 0
        raw_unk = _safe_finite_float(latest_rec.get("unknown_order_count"))
        unk_cnt = max(0, int(raw_unk)) if raw_unk is not None else 0
        if age > 30:
            st = "STALE"
        elif unk_cnt > 0:
            st = "UNKNOWN_ORDERS"
        elif not latest_rec.get("in_sync", False):
            st = "DRIFT"
        else:
            st = "OK"
        return ReconciliationSnapshot(st, disc, comp_at)

    def build_trading_snapshot(self) -> TradingSnapshot:
        now = datetime.now(timezone.utc)
        raw_mode = getattr(self, "execution_mode", TradingMode.LOCAL_PAPER)
        if isinstance(raw_mode, TradingMode):
            req_mode = raw_mode
        elif str(raw_mode) in {m.value for m in TradingMode}:
            req_mode = TradingMode(str(raw_mode))
        else:
            req_mode = TradingMode.LOCAL_PAPER

        recon_snap = self._parse_recon_snapshot(now)

        if req_mode == TradingMode.BITUNIX_LIVE:
            bclient = getattr(self, "bitunix_client", None)
            is_live_ok = bool(bclient is not None and getattr(bclient, "is_live", False))
            if not is_live_ok:
                ctx = RuntimeTradingContext.degraded_from_remote(
                    TradingMode.BITUNIX_LIVE,
                    account_id="bitunix-degraded",
                    venue="BITUNIX_LIVE",
                    reason="BITUNIX_AUTH_OR_CONNECTION_UNAVAILABLE",
                    connection_state=ConnectionState.AUTH_FAILED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BITUNIX_LIVE", False, False, None, None, "AUTH_FAILED", "Bitunix live unavailable; no fake paper values shown"),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", "USDT", None, None, "UNAVAILABLE", None, None),
                    account=AccountSnapshot(None, None, None, None, None, None, None, "USDT", source="UNAVAILABLE", timestamp=None),
                    positions=(),
                    open_orders=(),
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(False, ("VIEW", "REDUCE_ONLY", "CLOSE_ALL"), ("BITUNIX_UNAVAILABLE",)),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()
            t0 = time.perf_counter()
            try:
                t = bclient.fetch_ticker(self.active_bot.symbol) if hasattr(bclient, "fetch_ticker") else {}
                b = bclient.fetch_balance() if hasattr(bclient, "fetch_balance") else {}
                ps = bclient.fetch_positions() if hasattr(bclient, "fetch_positions") else []
                oo_fn = getattr(bclient, "fetch_open_orders", None)
                open_orders = tuple(oo_fn(self.active_bot.symbol) or ()) if callable(oo_fn) else ()
                latency_ms = round((time.perf_counter() - t0) * 1000)
                last_p = (t or {}).get("last")
                price = _safe_finite_decimal(last_p)
                acc = normalize_binance_balance(b or {}, default_currency=str((b or {}).get("settlement_currency", "USDT")), now=now)
                pos_snaps = normalize_remote_positions(ps or [], self.active_bot.symbol, "BITUNIX_LIVE", now)
                ctx = RuntimeTradingContext(
                    requested_mode=TradingMode.BITUNIX_LIVE,
                    effective_mode=TradingMode.BITUNIX_LIVE,
                    environment_id="live",
                    account_id="bitunix-live",
                    venue="BITUNIX_LIVE",
                    connection_state=ConnectionState.AUTHENTICATED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BITUNIX_LIVE", True, True, latency_ms, now),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", acc.currency, price, price, "EXCHANGE_REST", now, 0.0, "RECEIVE_TIME"),
                    account=acc,
                    positions=pos_snaps,
                    open_orders=open_orders,
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(True, ("VIEW", "OPEN_LONG", "OPEN_SHORT", "REDUCE_ONLY", "CLOSE_ALL"), ()),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()
            except Exception as exc:
                ctx = RuntimeTradingContext.degraded_from_remote(
                    TradingMode.BITUNIX_LIVE,
                    account_id="bitunix-degraded",
                    venue="BITUNIX_LIVE",
                    reason=f"BITUNIX_FETCH_FAILED:{type(exc).__name__}",
                    connection_state=ConnectionState.DEGRADED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BITUNIX_LIVE", False, True, None, None, "DEGRADED", f"Bitunix live fetch failed: {type(exc).__name__}"),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", "USDT", None, None, "UNAVAILABLE", None, None),
                    account=AccountSnapshot(None, None, None, None, None, None, None, "USDT", source="UNAVAILABLE", timestamp=None),
                    positions=(),
                    open_orders=(),
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(False, ("VIEW", "REDUCE_ONLY", "CLOSE_ALL"), ("BITUNIX_FETCH_FAILED",)),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()

        if req_mode == TradingMode.BINANCE_TESTNET:
            t0 = time.perf_counter()
            probe_fn = getattr(self.testnet_client, "probe_authenticated_connection", None)
            is_connected = bool(getattr(self.testnet_client, "is_connected", False)) and not bool(getattr(self.testnet_client, "mock_mode", True))
            if callable(probe_fn):
                _p401_probe_guard = "P401_TESTNET_PROBE_TRY_GUARD"
                try:
                    probe = probe_fn()
                    is_connected = bool(getattr(probe, "authenticated", False))
                except Exception:
                    is_connected = False
            if not is_connected:
                ctx = RuntimeTradingContext.degraded_from_remote(
                    TradingMode.BINANCE_TESTNET,
                    account_id="testnet-degraded",
                    venue="BINANCE_TESTNET",
                    reason="TESTNET_AUTH_OR_CONNECTION_UNAVAILABLE",
                    connection_state=ConnectionState.AUTH_FAILED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BINANCE_TESTNET", False, False, None, None, "AUTH_FAILED", "Remote testnet unavailable; no fake values shown"),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", "USDT", None, None, "UNAVAILABLE", None, None),
                    account=AccountSnapshot(None, None, None, None, None, None, None, "USDT", source="UNAVAILABLE", timestamp=None),
                    positions=(),
                    open_orders=(),
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(False, ("VIEW", "CANCEL_ENTRY_ORDERS", "REDUCE_ONLY", "CLOSE_ALL"), ("TESTNET_UNAVAILABLE",)),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()

            try:
                t = self.testnet_client.fetch_ticker(self.active_bot.symbol) or {}
                b = self.testnet_client.fetch_balance() or {}
                ps = self.testnet_client.fetch_positions() or []
                oo_fn = getattr(self.testnet_client, "fetch_open_orders", None)
                open_orders = tuple(oo_fn(self.active_bot.symbol) or ()) if callable(oo_fn) else ()
                latency_ms = round((time.perf_counter() - t0) * 1000)

                _p401_price_guard = "P401_TESTNET_SAFE_DECIMAL_GUARD"
                last_p = t.get("last")
                price = _safe_finite_decimal(last_p)
                mkt_ts = now
                stale_s = 0.0
                ts_src = "RECEIVE_TIME"

                acc = normalize_binance_balance(b, default_currency=str(b.get("settlement_currency", "USDT")), now=now)
                pos_snaps = normalize_remote_positions(ps, self.active_bot.symbol, "BINANCE_TESTNET", now)
                ctx = RuntimeTradingContext(
                    requested_mode=TradingMode.BINANCE_TESTNET,
                    effective_mode=TradingMode.BINANCE_TESTNET,
                    environment_id="testnet",
                    account_id="binance-testnet",
                    venue="BINANCE_TESTNET",
                    connection_state=ConnectionState.AUTHENTICATED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BINANCE_TESTNET", True, True, latency_ms, now),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", acc.currency, price, price, "EXCHANGE_REST", mkt_ts, stale_s, ts_src),
                    account=acc,
                    positions=pos_snaps,
                    open_orders=open_orders,
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(True, ("VIEW", "OPEN_LONG", "OPEN_SHORT", "REDUCE_ONLY", "CLOSE_ALL"), ()),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()
            except Exception as exc:
                ctx = RuntimeTradingContext.degraded_from_remote(
                    TradingMode.BINANCE_TESTNET,
                    account_id="testnet-degraded",
                    venue="BINANCE_TESTNET",
                    reason=f"TESTNET_FETCH_FAILED:{type(exc).__name__}",
                    connection_state=ConnectionState.DEGRADED,
                )
                return TradingSnapshot(
                    context=ctx,
                    connection=ConnectionSnapshot("BINANCE_TESTNET", False, True, None, None, "DEGRADED", f"Binance testnet fetch failed: {type(exc).__name__}"),
                    market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", "USDT", None, None, "UNAVAILABLE", None, None),
                    account=AccountSnapshot(None, None, None, None, None, None, None, "USDT", source="UNAVAILABLE", timestamp=None),
                    positions=(),
                    open_orders=(),
                    reconciliation=recon_snap,
                    risk=RiskSnapshot(False, ("VIEW", "CANCEL_ENTRY_ORDERS", "REDUCE_ONLY", "CLOSE_ALL"), ("TESTNET_FETCH_FAILED",)),
                    configured_strategy=self.bot_strategy_name,
                    effective_strategy=self.bot_strategy_name,
                    model_id=None,
                ).validated()

        ctx = RuntimeTradingContext.local_paper()
        mds = getattr(self, "market_data_service", None) or MarketDataService(getattr(self, "public_market_adapter", None))
        broker = getattr(self, "paper_broker", None) or PaperBroker(self.active_bot)
        tick = mds.get_latest_tick(self.active_bot.symbol, now=now)
        stale_s = max(0.0, (now - tick.event_time).total_seconds()) if tick.event_time else None
        pos_snaps = broker.fetch_positions(tick.price, now=now)
        open_orders = broker.fetch_open_orders()
        acc_snap = broker.account_snapshot(pos_snaps, now=now)
        paper_recon = broker.reconcile(now=now)
        return TradingSnapshot(
            context=ctx,
            connection=ConnectionSnapshot("LOCAL", True, True, 0, now),
            market=MarketSnapshot(self.active_bot.symbol, self.active_bot.symbol, "PERPETUAL", "USDT", tick.price, tick.price, tick.source, tick.event_time, stale_s, tick.timestamp_source),
            account=acc_snap,
            positions=pos_snaps,
            open_orders=open_orders,
            reconciliation=paper_recon,
            risk=RiskSnapshot(True, ("VIEW", "OPEN_LONG", "OPEN_SHORT", "REDUCE_ONLY", "CLOSE_ALL"), ()),
            configured_strategy=self.bot_strategy_name,
            effective_strategy=self.bot_strategy_name,
            model_id=None,
        ).validated()

    def add_log(self, msg: str):
        """寫入記憶體並同步持久化到 SQLite 磁碟"""
        ts = _now_taipei().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        with self._state_lock:
            self.bot_logs.append(formatted)
            if len(self.bot_logs) > 120:
                self.bot_logs.pop(0)
            strat_name = self.bot_strategy_name
            exec_mode = self.execution_mode
            bot_pos = self.active_bot.position
            bot_bal = self.active_bot.balance_usdt

        try:
            now_dt = _now_taipei().strftime("%Y-%m-%d %H:%M:%S")
            with closing(open_managed_connection(_resolve_state_db_path())) as conn:
                cur = conn.cursor()
                cur.execute("INSERT INTO bot_logs (timestamp, message) VALUES (?, ?)", (ts, msg))
                if not (hasattr(self, "_is_external_crypto_headless_active") and self._is_external_crypto_headless_active()):
                    cur.execute(
                        "REPLACE INTO bot_state (key, value, updated_at) VALUES ('bot_strategy_name', ?, ?)",
                        (strat_name, now_dt),
                    )
                    cur.execute(
                        "REPLACE INTO bot_state (key, value, updated_at) VALUES ('execution_mode', ?, ?)",
                        (exec_mode, now_dt),
                    )
                    cur.execute(
                        "REPLACE INTO bot_state (key, value, updated_at) VALUES ('position', ?, ?)",
                        (str(bot_pos), now_dt),
                    )
                    cur.execute(
                        "REPLACE INTO bot_state (key, value, updated_at) VALUES ('balance_usdt', ?, ?)",
                        (str(bot_bal), now_dt),
                    )
                conn.commit()
        except Exception as _silent_exc:
            _logger.debug("persist bot log skipped: %s", _silent_exc)

    def read_brain_pending_telemetry(self, data_dir: str | Path | None = None) -> dict[str, Any]:
        import json as _json
        path = self._resolve_freshest_snapshot("brain_pending_status.json", data_dir=data_dir)
        if not path.is_file():
            return {"available": False, "pyramid_coverage": {}, "miner_stats": {}, "pending_count": 0, "consultant_reserve_count": 0}
        try:
            raw = _json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as _exc:
            _logger.debug("read_brain_pending_telemetry skipped: %s", _exc)
            return {"available": False, "pyramid_coverage": {}, "miner_stats": {}, "pending_count": 0, "consultant_reserve_count": 0}
        if not isinstance(raw, dict):
            return {"available": False, "pyramid_coverage": {}, "miner_stats": {}, "pending_count": 0, "consultant_reserve_count": 0}
        return {
            "available": True,
            "updated_at_taipei": raw.get("updated_at_taipei") or raw.get("updated_at_utc") or "",
            "pyramid_coverage": raw.get("pyramid_coverage") or {},
            "miner_stats": raw.get("miner_stats") or {},
            "pending_count": int(raw.get("pending_count") or 0),
            "consultant_reserve_count": int(raw.get("consultant_reserve_count") or 0),
        }

    @staticmethod
    def _resolve_freshest_snapshot(filename: str, data_dir: str | Path | None = None) -> Path:
        base = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent.parent / "data_persistence"
        st_env = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
        cands = [base / filename]
        if st_env:
            cands.insert(0, Path(st_env) / filename)
        elif os.name == "nt":
            cands.insert(0, Path(r"C:\quant_envs\state") / filename)
        existing = [p for p in cands if p.is_file()]
        if not existing:
            return base / filename
        return max(existing, key=lambda p: p.stat().st_mtime)

    def read_crypto_pnl_telemetry(self, data_dir: str | Path | None = None) -> dict[str, Any]:
        import json as _json
        path = self._resolve_freshest_snapshot("crypto_pnl_status.json", data_dir=data_dir)
        if not path.is_file():
            return {"available": False, "active_strategies": [], "monitored_symbols": [], "sqlite": {}, "exchange_income": {}}
        try:
            raw = _json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as _exc:
            _logger.debug("read_crypto_pnl_telemetry skipped: %s", _exc)
            return {"available": False, "active_strategies": [], "monitored_symbols": [], "sqlite": {}, "exchange_income": {}}
        if not isinstance(raw, dict):
            return {"available": False, "active_strategies": [], "monitored_symbols": [], "sqlite": {}, "exchange_income": {}}
        sq = raw.get("sqlite") or {}
        ex = raw.get("exchange") or {}
        _raw_rpnl = float(sq.get("realized_pnl_usdt") or 0.0)
        _adj_rpnl = float(sq.get("reconciliation_adjustment_usdt") or raw.get("reconciliation_adjustment_usdt") or 0.0)
        _adj_total = sq.get("adjusted_realized_pnl_usdt")
        if _adj_total is None:
            _adj_total = round(_raw_rpnl + _adj_rpnl, 4)
        return {
            "available": True,
            "updated_at_taipei": raw.get("updated_at_taipei") or raw.get("updated_at_utc") or "",
            "trading_mode": ex.get("trading_mode") or raw.get("trading_mode") or "",
            "total_equity_usdt": ex.get("total_equity_usdt"),
            "active_strategies": list(ex.get("active_strategies") or raw.get("active_strategies") or []),
            "monitored_symbols": list(ex.get("monitored_symbols") or []),
            "sqlite": {
                "total_closes": int(sq.get("total_closes") or 0),
                "win_rate_pct": sq.get("win_rate_pct", 0.0),
                "realized_pnl_usdt": sq.get("realized_pnl_usdt", 0.0),
                "reconciliation_adjustment_usdt": _adj_rpnl,
                "adjusted_realized_pnl_usdt": _adj_total,
                "total_fees_usdt": sq.get("total_fees_usdt", 0.0),
            },
            "exchange_income": ex.get("exchange_income") or {},
        }


    def _read_json_file_safe(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _count_ai_pool_file_cached(self, bf: Path) -> int:
        try:
            st = bf.stat()
            sig = (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return 0
        cache = getattr(self, "_pool_count_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._pool_count_cache = cache
        key = str(bf.resolve())
        hit = cache.get(key)
        if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
            return hit[2]
        try:
            raw = json.loads(bf.read_text(encoding="utf-8-sig"))
        except Exception:
            return 0
        from worldquant_brain.telemetry_contract import extract_ai_pool_batch_items
        _items, cnt = extract_ai_pool_batch_items(raw)
        if cnt == 0 and isinstance(raw, dict):
            cnt = int(raw.get("total_candidates") or raw.get("pending_count") or raw.get("count") or 0)
        cache[key] = (sig[0], sig[1], cnt)
        return cnt

    @staticmethod
    def _format_missing_pyramid_target(item: Any) -> str:
        if isinstance(item, dict):
            reg = str(item.get("region") or "").strip().upper()
            delay = item.get("delay")
            cat = str(item.get("category") or "").strip()
            have = item.get("have")
            target = item.get("target")
            head = " ".join(p for p in (reg, f"D{delay}" if delay is not None else "", cat) if p)
            if have is not None and target is not None:
                return f"{head} ({have}/{target})" if head else f"{have}/{target}"
            return head or str(item)
        return str(item)

    def get_gold_consultant_war_room(self) -> dict[str, Any]:
        now_m = time.monotonic()
        with self._TELEMETRY_CACHE_LOCK:
            cache = getattr(self, "_war_room_cache", None)
            if isinstance(cache, tuple) and len(cache) == 2 and (now_m - cache[0]) < 15.0:
                return cache[1]

        root = Path(__file__).resolve().parent.parent
        dp = root / "data_persistence"
        try:
            from worldquant_brain.account_telemetry import load_cached_brain_account_telemetry

            acct = load_cached_brain_account_telemetry(root=root) or {}
        except Exception:
            acct = self._read_json_file_safe(dp / "brain_account_telemetry.json")
        pend = self._read_json_file_safe(self._resolve_freshest_snapshot("brain_pending_status.json", data_dir=dp))

        all_regions = ["USA", "EUR", "GBR", "GLB", "IND", "DEU", "ASI", "JPN", "CHN", "AMR", "HKG", "KOR", "TWN"]
        unlocked_raw = pend.get("regions_unlocked")
        if isinstance(unlocked_raw, list) and unlocked_raw:
            unlocked = [str(r).strip().upper() for r in unlocked_raw if str(r).strip()]
        else:
            unlocked = ["USA", "EUR", "GBR", "GLB", "IND", "DEU", "ASI", "JPN", "CHN", "AMR"]
        unlocked_set = set(unlocked)
        locked = [r for r in all_regions if r not in unlocked_set]

        pyr_cov = pend.get("pyramid_coverage") if isinstance(pend.get("pyramid_coverage"), dict) else {}
        master_target = 31
        plat_filled = int(_safe_finite_float(acct.get("pyramid_filled")) or 0)
        plat_total = int(_safe_finite_float(acct.get("pyramid_total")) or 211)
        bp_filled = pyr_cov.get("filled_pyramids")
        filled_val = int(_safe_finite_float(bp_filled) if bp_filled is not None else plat_filled)
        bp_total = int(_safe_finite_float(pyr_cov.get("total_blueprint_pyramids")) or master_target)
        cov_ratio = _safe_finite_float(pyr_cov.get("coverage_ratio"))
        if cov_ratio is None:
            cov_ratio = round(min(1.0, filled_val / max(1, bp_total)), 4)
        missing_targets = pyr_cov.get("missing_targets") if isinstance(pyr_cov.get("missing_targets"), list) else []
        if not missing_targets and isinstance(acct.get("pyramid_missing_themes"), list):
            missing_targets = acct.get("pyramid_missing_themes")

        osm_score = acct.get("osmosis_score")
        osm_regions = int(_safe_finite_float(acct.get("osmosis_regions")) or 0)
        next_goal = acct.get("next_goal") if isinstance(acct.get("next_goal"), dict) else {}

        miner_stats = pend.get("miner_stats") if isinstance(pend.get("miner_stats"), dict) else {}
        cand_counts = pend.get("candidate_pool_counts") if isinstance(pend.get("candidate_pool_counts"), dict) else {}
        stage2_queued = 0
        dispatched_total = 0
        dispatched_1h = 0
        dispatched_24h = 0
        vault_db_path = Path(
            resolve_sqlite_path(
                "ALPHA_VAULT_DB_PATH",
                "alpha_vault.db",
                str(dp / "alpha_vault.db"),
            )
        )
        pool_dir = root / "ai_tuned_alphas"
        batch_files = 0
        master_total = 0
        non_master_total = 0
        master_mtime_utc_iso: str | None = None
        if pool_dir.exists() and pool_dir.is_dir():
            files = sorted(pool_dir.glob("ai_tuned_batch_*.json"))
            batch_files = len(files)
            master_path = pool_dir / "ai_tuned_batch_master.json"
            if master_path.is_file():
                master_total = self._count_ai_pool_file_cached(master_path)
                try:
                    master_mtime_utc_iso = datetime.fromtimestamp(
                        master_path.stat().st_mtime,
                        tz=timezone.utc,
                    ).isoformat()
                except OSError:
                    master_mtime_utc_iso = None
            for bf in files:
                if bf.name == "ai_tuned_batch_master.json":
                    continue
                non_master_total += self._count_ai_pool_file_cached(bf)

        dispatched_since_master = 0
        if vault_db_path.exists():
            try:
                import sqlite3 as _sq_wr
                with closing(_sq_wr.connect(f"file:{vault_db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)) as conn:
                    tables = {
                        str(r[0])
                        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    if "afv2_queue" in tables:
                        q_cols = {
                            str(r[1])
                            for r in conn.execute("PRAGMA table_info(afv2_queue)").fetchall()
                            if len(r) > 1
                        }
                        if "queue_type" in q_cols:
                            row = conn.execute(
                                "SELECT COUNT(*) FROM afv2_queue WHERE queue_type IN ('STAGE2_FULL_PROMOTE', 'FULL_PROMOTE') AND status='PENDING'"
                            ).fetchone()
                        elif "stage" in q_cols:
                            row = conn.execute(
                                "SELECT COUNT(*) FROM afv2_queue WHERE stage IN ('STAGE2_FULL_PROMOTE', 'FULL_PROMOTE') AND status='PENDING'"
                            ).fetchone()
                        else:
                            row = None
                        stage2_queued = int(row[0] or 0) if row else 0
                    if "ai_tuned_ingest_history" in tables:
                        row_all = conn.execute("SELECT COUNT(*) FROM ai_tuned_ingest_history").fetchone()
                        dispatched_total = int(row_all[0] or 0) if row_all else 0
                        cutoff_1h = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
                        cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
                        row_1h = conn.execute(
                            "SELECT COUNT(*) FROM ai_tuned_ingest_history WHERE ingested_at >= ?",
                            (cutoff_1h,),
                        ).fetchone()
                        row_24h = conn.execute(
                            "SELECT COUNT(*) FROM ai_tuned_ingest_history WHERE ingested_at >= ?",
                            (cutoff_24h,),
                        ).fetchone()
                        dispatched_1h = int(row_1h[0] or 0) if row_1h else 0
                        dispatched_24h = int(row_24h[0] or 0) if row_24h else 0
                        if master_mtime_utc_iso is not None:
                            row_m = conn.execute(
                                "SELECT COUNT(*) FROM ai_tuned_ingest_history WHERE ingested_at >= ?",
                                (master_mtime_utc_iso,),
                            ).fetchone()
                            dispatched_since_master = int(row_m[0] or 0) if row_m else 0
            except Exception as exc:
                _logger.debug("war room db read skipped: %s", exc)

        if master_total > 0:
            pending_estimate = max(0, master_total + non_master_total - dispatched_since_master)
        else:
            pending_estimate = max(0, non_master_total - dispatched_total)

        drain_per_hour = float(dispatched_1h) if dispatched_1h > 0 else round(dispatched_24h / 24.0, 1)

        telemetry_age_min: float | None = None
        miner_stale = False
        raw_upd_utc = str(pend.get("updated_at_utc") or "").strip()
        if raw_upd_utc:
            try:
                upd_dt = datetime.fromisoformat(raw_upd_utc.replace("Z", "+00:00"))
                if upd_dt.tzinfo is None:
                    upd_dt = upd_dt.replace(tzinfo=timezone.utc)
                telemetry_age_min = round(max(0.0, (datetime.now(timezone.utc) - upd_dt).total_seconds() / 60.0), 1)
                miner_stale = telemetry_age_min > 30.0
            except Exception:
                telemetry_age_min = None

        _cum_totals = (pend.get("miner_stats_cumulative") or {}).get("totals") if isinstance(pend.get("miner_stats_cumulative"), dict) else {}
        if isinstance(_cum_totals, dict) and _cum_totals.get("completed") is not None:
            _cum_done = int(_safe_finite_float(_cum_totals.get("completed")) or 0)
            _cum_acc = int(_safe_finite_float(_cum_totals.get("accepted")) or 0)
            _cum_qf = int(_safe_finite_float(_cum_totals.get("quota_free_sims")) or 0)
        elif isinstance(miner_stats, dict) and miner_stats.get("completed") is not None:
            _cum_done = int(_safe_finite_float(miner_stats.get("completed")) or 0)
            _cum_acc = int(_safe_finite_float(miner_stats.get("accepted")) or 0)
            _cum_qf = int(_safe_finite_float(miner_stats.get("quota_free_sims")) or 0)
        else:
            _cum_done = 0
            _cum_acc = 0
            _cum_qf = 0
        _pend_list = pend.get("pending_alphas") if isinstance(pend.get("pending_alphas"), list) else []
        _elite_cnt = 0
        _pp_cnt = 0
        for _pa in _pend_list:
            if not isinstance(_pa, dict):
                continue
            if bool(_pa.get("corr_blocked")):
                continue
            _pa_corr_blk = False
            for _ck in ("prod_correlation", "self_correlation", "local_self_correlation"):
                _cv = _safe_finite_float(_pa.get(_ck))
                if _cv is not None and abs(_cv) >= 0.68:
                    _pa_corr_blk = True
                    break
            if _pa_corr_blk:
                continue
            _pa_sh = _safe_finite_float(_pa.get("sharpe")) or 0.0
            _pa_fit = _safe_finite_float(_pa.get("fitness")) or 0.0
            if _pa_sh >= 1.58 and _pa_fit >= 1.00:
                _elite_cnt += 1
            elif _pa_sh >= 1.00 and _pa_fit >= 0.50:
                _pp_cnt += 1
        payload: dict[str, Any] = {
            "success": True,
            "tier": str(acct.get("level") or "GOLD").upper(),
            "account_id": "FJ10089",
            "updated_at_taipei": str(pend.get("updated_at_taipei") or acct.get("updated_at_taipei") or ""),
            "telemetry_age_min": telemetry_age_min,
            "miner_stale": miner_stale,
            "daily_accepted_zero_alert": bool(_cum_done >= 50 and _cum_acc == 0),
            "daily_completed_total": _cum_done,
            "daily_accepted_total": _cum_acc,
            "regions_total": len(all_regions),
            "regions_unlocked": unlocked,
            "regions_unlocked_count": len(unlocked),
            "regions_locked": locked,
            "pyramid": {
                "filled": filled_val,
                "master_target": master_target,
                "platform_filled": plat_filled,
                "platform_total": plat_total,
                "coverage_ratio": round(float(cov_ratio), 4),
                "coverage_pct": round(min(100.0, float(cov_ratio) * 100.0), 1),
                "missing_targets": [self._format_missing_pyramid_target(x) for x in missing_targets[:8]],
            },
            "osmosis": {
                "regions": osm_regions,
                "score_entries": len(osm_score) if isinstance(osm_score, list) else 0,
                "alpha_count": int(_safe_finite_float(acct.get("alpha_count")) or 0),
                "next_goal": {
                    "current_level": str(next_goal.get("current_level") or "GOLD"),
                    "next_target": str(next_goal.get("next_target") or "EXPERT"),
                    "need_alphas": int(_safe_finite_float(next_goal.get("need_alphas")) or 0),
                    "need_pyramids": int(_safe_finite_float(next_goal.get("need_pyramids")) or 0),
                    "need_regions": int(_safe_finite_float(next_goal.get("need_regions")) or 0),
                    "gaps": [str(g) for g in (next_goal.get("gaps") or [])[:6]],
                },
            },
            "power_pool": {
                "pending_count": int(_safe_finite_float(pend.get("pending_count")) or 0),
                "consultant_elites_count": _elite_cnt,
                "power_pool_candidates_count": _pp_cnt,
                "quota_free_sims_total": _cum_qf,
                "superalpha_ready_count": int(_safe_finite_float(pend.get("superalpha_ready_count")) or 0),
                "superalpha_baskets_count": int(_safe_finite_float(pend.get("superalpha_basket_count")) or 0),
                "consultant_reserve_count": int(_safe_finite_float(pend.get("consultant_reserve_count")) or 0),
                "accepted_total": int(_safe_finite_float(miner_stats.get("accepted")) or 0),
                "projected_24h_base": int(_safe_finite_float(miner_stats.get("projected_24h_base")) or 0),
                "projected_24h_extra": int(_safe_finite_float(miner_stats.get("projected_24h_extra")) or 0),
                "projected_24h_total": int(_safe_finite_float(miner_stats.get("projected_24h_total")) or 0),
                "submitted_total": int(
                    _safe_finite_float(cand_counts.get("SUBMITTED"))
                    or _safe_finite_float(miner_stats.get("submitted"))
                    or 0
                ),
            },
            "stage2_full_promote": {
                "queued_pending": stage2_queued,
                "seeds_promoted": int(_safe_finite_float(miner_stats.get("seeds_promoted")) or 0),
            },
            "ai_tuned_pool": {
                "batch_files": batch_files,
                "master_total": master_total,
                "pending_estimate": pending_estimate,
                "dispatched_total": dispatched_total,
                "dispatched_1h": dispatched_1h,
                "dispatched_24h": dispatched_24h,
                "drain_per_hour": drain_per_hour,
            },
        }
        with self._TELEMETRY_CACHE_LOCK:
            self._war_room_cache = (time.monotonic(), payload)
        return payload

    def get_srm_system_health(self, *, cache_ttl_sec: float = 8.0) -> dict[str, Any]:
        root = Path(getattr(self, "base_dir", Path(__file__).resolve().parents[1]))
        _srm_ck = f"srm_sys:{root}"
        _now_m = time.monotonic()
        with self._TELEMETRY_CACHE_LOCK:
            _hit = self._TELEMETRY_TTL_CACHE.get(_srm_ck)
            if _hit is not None and (_now_m - _hit[0]) < max(0.0, float(cache_ttl_sec)):
                return dict(_hit[2])
        dp = root / "data_persistence"
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
        runtime_dir = Path(os.getenv("QUANT_LOCAL_RUNTIME_DIR") or r"C:\quant_envs\runtime")
        maint: dict[str, Any] = {}
        try:
            mp = dp / "srm_maintenance_status.json"
            if mp.is_file():
                raw = json.loads(mp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(raw, dict):
                    maint = raw
        except Exception as exc:
            _logger.debug("get_srm_system_health maint read skipped: %s", exc)
        db_wal_mb: dict[str, float] = {}
        for db_name in ("alpha_vault.db", "system_state.db", "ev_priority_queue.db"):
            wp = state_dir / f"{db_name}-wal"
            try:
                db_wal_mb[db_name] = round(wp.stat().st_size / (1024.0 * 1024.0), 3) if wp.is_file() else 0.0
            except OSError:
                db_wal_mb[db_name] = 0.0
        wd_log = runtime_dir / "logs" / "watchdog_audit.log"
        wd_age_min: float | None = None
        if wd_log.is_file():
            try:
                wd_age_min = round(max(0.0, (time.time() - wd_log.stat().st_mtime) / 60.0), 1)
            except OSError:
                wd_age_min = None
        wd_state: dict[str, Any] = {}
        try:
            wsp = state_dir / "watchdog_restart_state.json"
            if wsp.is_file():
                raw_w = json.loads(wsp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(raw_w, dict):
                    wd_state = raw_w
        except Exception as exc:
            _logger.debug("get_srm_system_health watchdog state read skipped: %s", exc)
        rclone_st: dict[str, Any] = {}
        try:
            rp = state_dir / "rclone_sync_status.json"
            if rp.is_file():
                raw_r = json.loads(rp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(raw_r, dict):
                    rclone_st = raw_r
        except Exception as exc:
            _logger.debug("get_srm_system_health rclone status read skipped: %s", exc)
        cb_open = 0
        try:
            cbp = state_dir / "miner_circuit_breaker.json"
            if cbp.is_file():
                cb_raw = json.loads(cbp.read_text(encoding="utf-8", errors="ignore"))
                subs = cb_raw.get("submodules") if isinstance(cb_raw, dict) else {}
                if isinstance(subs, dict):
                    cb_open = sum(1 for v in subs.values() if isinstance(v, dict) and str(v.get("status") or "").upper() == "OPEN")
        except Exception as exc:
            _logger.debug("get_srm_system_health cb read skipped: %s", exc)
        sync_paused = (runtime_dir / "sync_pause.lock").is_file()
        _srm_out = {
            "ok": bool(maint.get("ok", True)) and not sync_paused and int(rclone_st.get("exit_code", 0) or 0) == 0,
            "watchdog_log_age_min": wd_age_min,
            "watchdog_stale": bool(wd_age_min is not None and wd_age_min > 15.0),
            "watchdog_crash_loop_count": int(wd_state.get("crash_loop_count") or 0),
            "watchdog_backoff_until_utc": wd_state.get("backoff_until_utc"),
            "sqlite_wal_mb": db_wal_mb,
            "sqlite_maintenance_ok": bool(maint.get("ok")) if "ok" in maint else None,
            "sqlite_maintenance_updated_at_utc": str(maint.get("updated_at_utc") or ""),
            "rclone_sync": {
                "mode": str(rclone_st.get("mode") or "UNKNOWN"),
                "exit_code": rclone_st.get("exit_code"),
                "updated_at_utc": str(rclone_st.get("updated_at_utc") or ""),
                "pause_lock": sync_paused,
                "conflict_count": int(rclone_st.get("conflict_count") or 0),
            },
            "circuit_breaker_open_count": cb_open,
        }
        with self._TELEMETRY_CACHE_LOCK:
            self._TELEMETRY_TTL_CACHE[_srm_ck] = (time.monotonic(), 0.0, _srm_out)
        return dict(_srm_out)

    def get_crypto_guardrails_telemetry(self) -> dict[str, Any]:
        root = Path(__file__).resolve().parent.parent
        dp = root / "data_persistence"
        pnl = self._read_json_file_safe(dp / "crypto_pnl_status.json")
        hb = self._read_json_file_safe(dp / "crypto_bot_heartbeat.json")

        default_strats = [
            "VolTargetTSMOMStrategy",
            "VolSqueezeFundingStrategy",
        ]
        ap_data = self._read_json_file_safe(dp / "approved_crypto_profiles.json")
        ap_profiles = ap_data.get("profiles") if isinstance(ap_data.get("profiles"), list) else []
        strat_name_map = {
            "vol_target_tsmom_4h": "VolTargetTSMOMStrategy",
            "vol_squeeze_funding_4h": "VolSqueezeFundingStrategy",
        }
        derived_strats: list[str] = []
        for prof in ap_profiles:
            if not isinstance(prof, dict):
                continue
            if str(prof.get("verdict") or "").strip().upper() not in ("PROMOTE", "PAPER_ONLY"):
                continue
            sname = str(prof.get("strategy_name") or "").strip()
            if not sname:
                continue
            mapped = strat_name_map.get(sname.lower(), sname)
            if mapped not in derived_strats:
                derived_strats.append(mapped)
        fallback_strats = derived_strats or default_strats
        raw_strats = pnl.get("active_strategies")
        active_strats = (
            [str(s) for s in raw_strats if str(s).strip()]
            if isinstance(raw_strats, list) and raw_strats
            else fallback_strats
        )

        max_lev_env = _safe_finite_float(get_env("CRYPTO_PYRAMID_MAX_TOTAL_LEVERAGE", "2.5"))
        max_total_lev = max_lev_env if (max_lev_env is not None and max_lev_env > 0) else 2.5

        ex_info = pnl.get("exchange") if isinstance(pnl.get("exchange"), dict) else {}
        ex_income = ex_info.get("exchange_income") if isinstance(ex_info.get("exchange_income"), dict) else {}

        equity = _safe_finite_float(
            hb.get("total_equity_usdt")
            if hb.get("total_equity_usdt") is not None
            else ex_info.get("total_equity_usdt")
        )
        notional = _safe_finite_float(
            hb.get("total_notional_usdt")
            if hb.get("total_notional_usdt") is not None
            else (
                hb.get("gross_notional_usdt")
                if hb.get("gross_notional_usdt") is not None
                else (
                    ex_info.get("total_notional_usdt")
                    if ex_info.get("total_notional_usdt") is not None
                    else ex_info.get("gross_notional_usdt")
                )
            )
        )
        if notional is None:
            open_pos = ex_info.get("open_positions")
            if isinstance(open_pos, list) and (open_pos or ex_info.get("connected") is True):
                tot_n = 0.0
                for row in open_pos:
                    if not isinstance(row, dict):
                        continue
                    sz = _safe_finite_float(row.get("size") or row.get("contracts") or row.get("qty")) or 0.0
                    px = _safe_finite_float(row.get("mark_price") or row.get("entry_price")) or 0.0
                    tot_n += abs(sz * px)
                notional = round(tot_n, 4)
            elif isinstance(hb.get("symbols"), list):
                tot_n = 0.0
                for row in hb.get("symbols"):
                    if not isinstance(row, dict):
                        continue
                    if str(row.get("position_side") or "FLAT").upper() == "FLAT":
                        continue
                    sz = _safe_finite_float(row.get("position")) or 0.0
                    px = _safe_finite_float(row.get("entry_price")) or 0.0
                    tot_n += abs(sz * px)
                notional = round(tot_n, 4)
        cur_lev = round(notional / equity, 2) if (equity and equity > 0 and notional is not None) else None

        funding_raw = _safe_finite_float(
            hb.get("funding_rate_8h")
            if hb.get("funding_rate_8h") is not None
            else hb.get("avg_funding_rate_8h")
        )
        funding_bps = round(funding_raw * 10000.0, 2) if funding_raw is not None else None

        funding_usdt = _safe_finite_float(
            hb.get("funding_pnl_usdt")
            if hb.get("funding_pnl_usdt") is not None
            else ex_info.get("funding_pnl_usdt")
            if ex_info.get("funding_pnl_usdt") is not None
            else ex_income.get("funding_fee_usdt")
        )
        fees_usdt = _safe_finite_float(
            hb.get("total_fees_usdt")
            if hb.get("total_fees_usdt") is not None
            else (pnl.get("sqlite") or {}).get("total_fees_usdt")
            if isinstance(pnl.get("sqlite"), dict)
            else None
        )
        net_carry_usdt = _safe_finite_float(hb.get("net_carry_usdt"))
        if net_carry_usdt is None and (funding_usdt is not None or fees_usdt is not None):
            net_carry_usdt = round((funding_usdt or 0.0) - (fees_usdt or 0.0), 4)

        return {
            "settlement_currency": "USDT",
            "active_strategies": active_strats,
            "hard_sl_floor_pct": 1.5,
            "max_total_leverage": max_total_lev,
            "current_leverage": cur_lev,
            "funding_rate_8h_bps": funding_bps,
            "funding_pnl_usdt": round(funding_usdt, 4) if funding_usdt is not None else None,
            "fees_usdt": round(fees_usdt, 4) if fees_usdt is not None else None,
            "net_carry_usdt": round(net_carry_usdt, 4) if net_carry_usdt is not None else None,
            "maker_priority": True,
            "bot_pid": int(_safe_finite_float(hb.get("pid")) or 0) or None,
            "cycle": int(_safe_finite_float(hb.get("cycle")) or 0) or None,
            "trading_mode": str(pnl.get("trading_mode") or hb.get("trading_mode") or "BINANCE_TESTNET"),
        }

    def search_local_kb(
        self,
        query: str,
        *,
        kb: str = "all",
        top: int = 8,
        index_path: Path | None = None,
    ) -> dict[str, Any]:
        q = str(query or "").strip()
        try:
            from scripts.kb_pipeline import VALID_KBS, get_index_stats, search_kb
        except Exception as exc:
            return {
                "success": False,
                "error": f"KB_PIPELINE_IMPORT_FAILED:{type(exc).__name__}",
                "query": q,
                "kb": "all",
                "total_docs": 0,
                "count": 0,
                "results": [],
            }
        kb_clean = str(kb or "all").strip().lower()
        if kb_clean not in VALID_KBS:
            kb_clean = "all"
        cap = max(1, min(int(_safe_finite_float(top) or 8), 30))
        stats_total = 0
        try:
            st = get_index_stats(index_path=index_path)
            stats_total = int(st.get("total_searchable_docs") or st.get("total_docs") or 0)
        except Exception:
            stats_total = 0
        if not q:
            return {
                "success": True,
                "query": q,
                "kb": kb_clean,
                "total_docs": stats_total,
                "count": 0,
                "results": [],
            }
        try:
            rows = search_kb(q, kb=kb_clean, top=cap, index_path=index_path)
            trimmed = [
                {
                    "source_kb": str(r.get("source_kb") or ""),
                    "section_key": str(r.get("section_key") or ""),
                    "title": str(r.get("title") or "")[:200],
                    "tags": str(r.get("tags") or "")[:160],
                    "formula": str(r.get("formula") or "")[:360],
                    "body": str(r.get("body") or "")[:480],
                    "score": round(float(r.get("score") or 0.0), 4),
                }
                for r in rows
            ]
            return {
                "success": True,
                "query": q,
                "kb": kb_clean,
                "total_docs": stats_total,
                "count": len(trimmed),
                "results": trimmed,
            }
        except FileNotFoundError:
            return {
                "success": True,
                "query": q,
                "kb": kb_clean,
                "total_docs": 0,
                "count": 0,
                "results": [],
                "warning": "INDEX_NOT_BUILT",
            }
        except Exception as exc:
            return {
                "success": False,
                "error": f"KB_SEARCH_ERROR:{type(exc).__name__}",
                "query": q,
                "kb": kb_clean,
                "total_docs": stats_total,
                "count": 0,
                "results": [],
            }


    _TELEMETRY_CACHE_LOCK = threading.Lock()
    _TELEMETRY_TTL_CACHE: dict[str, tuple[float, tuple[float, ...], dict[str, Any]]] = {}
    _TELEMETRY_INDEX_INIT: set[str] = set()
    _CACHED_BLUEPRINT: list[tuple[str, int, str]] | None = None

    @staticmethod
    def _mtime_sig(*paths: Path) -> tuple[float, ...]:
        sig: list[float] = []
        for p in paths:
            try:
                sig.append(float(p.stat().st_mtime) if p.is_file() else 0.0)
            except OSError:
                sig.append(0.0)
        return tuple(sig)

    @classmethod
    def _get_cached_blueprint(cls) -> list[tuple[str, int, str]]:
        if cls._CACHED_BLUEPRINT is None:
            from worldquant_brain.consultant_rules import MASTER_30_PYRAMID_BLUEPRINT
            cls._CACHED_BLUEPRINT = [(str(r).upper(), int(d), str(c).lower()) for r, d, c in MASTER_30_PYRAMID_BLUEPRINT]
        return cls._CACHED_BLUEPRINT

    @classmethod
    def _ensure_telemetry_indexes(cls, db_path: Path, kind: str) -> None:
        del cls, db_path, kind
        return None

    def get_brain_forensics(self, *, force_refresh: bool = False, cache_ttl_sec: float | None = None) -> dict[str, Any]:
        import sqlite3 as _sq3

        base = Path(getattr(self, "base_dir", Path(__file__).resolve().parents[1]))
        dp = base / "data_persistence"
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
        db_path = state_dir / "alpha_vault.db"
        bps_p = dp / "brain_pending_status.json"
        fb_p = dp / "failed_checks_feedback.json"
        cf_p = dp / "continuous_feedback_state.json"
        sur_path = state_dir / "models" / "brain_surrogate_prescreener.pkl"
        eff_ttl = (0.0 if os.getenv("PYTEST_CURRENT_TEST") else 15.0) if cache_ttl_sec is None else float(cache_ttl_sec)
        cache_key = f"brain_forensics|{base.resolve()}|{state_dir.resolve()}"
        now_m = time.monotonic()
        if not force_refresh and eff_ttl > 0.0:
            with self._TELEMETRY_CACHE_LOCK:
                hit = self._TELEMETRY_TTL_CACHE.get(cache_key)
                if hit is not None and (now_m - hit[0]) < eff_ttl:
                    return dict(hit[2])

        bps: dict[str, Any] = {}
        try:
            bps_p = dp / "brain_pending_status.json"
            if bps_p.is_file():
                bps = json.loads(bps_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_brain_forensics pending read warning: %s", exc)

        fb: dict[str, Any] = {}
        try:
            fb_p = dp / "failed_checks_feedback.json"
            if fb_p.is_file():
                fb = json.loads(fb_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_brain_forensics feedback read warning: %s", exc)

        missing_map: dict[tuple[str, int, str], dict[str, Any]] = {}
        pyr_raw = bps.get("pyramid_coverage") or {}
        has_pyr_snapshot = isinstance(pyr_raw, dict) and ("missing_targets" in pyr_raw or "filled_pyramids" in pyr_raw)
        for mt in (pyr_raw.get("missing_targets") or []):
            if not isinstance(mt, dict):
                continue
            key = (str(mt.get("region") or "").upper(), int(mt.get("delay", 1) or 0), str(mt.get("category") or "").lower())
            missing_map[key] = mt

        pyramid_matrix: list[dict[str, Any]] = []
        try:
            for reg_u, dly_i, cat_l in self._get_cached_blueprint():
                key = (reg_u, dly_i, cat_l)
                mt = missing_map.get(key)
                default_have = 3 if has_pyr_snapshot else 0
                have = int(mt.get("have", default_have) if mt else default_have)
                target = int(mt.get("target", 3) if mt else 3)
                pyramid_matrix.append(
                    {
                        "region": key[0],
                        "delay": key[1],
                        "category": key[2],
                        "have": have,
                        "target": target,
                        "deficit": max(0, target - have),
                        "filled": have >= target,
                    }
                )
        except Exception as exc:
            _logger.debug("get_brain_forensics blueprint fallback: %s", exc)
            for (r, d, c), mt in missing_map.items():
                have = int(mt.get("have") or 0)
                target = int(mt.get("target") or 3)
                pyramid_matrix.append(
                    {"region": r, "delay": d, "category": c, "have": have, "target": target, "deficit": max(0, target - have), "filled": have >= target}
                )

        ms = bps.get("miner_stats") or {}
        mined_24h = int(ms.get("mined") or ms.get("submitted_sims") or 0)
        completed_24h = int(ms.get("completed") or 0)
        near_miss_24h = int(ms.get("near_miss") or 0)
        stage2_24h = int(ms.get("seeds_promoted") or 0)
        accepted_24h = int(ms.get("accepted") or 0)
        submitted_24h = int(ms.get("submitted") or 0)

        failure_codes_7d = dict(fb.get("failure_code_counts") or {})
        dataset_heatmap_7d: list[dict[str, Any]] = []
        region_funnel_24h: list[dict[str, Any]] = []
        if db_path.is_file():
            self._ensure_telemetry_indexes(db_path, "brain")
            conn = None
            try:
                conn = _sq3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)
                rows_combined = conn.execute(
                    """
                    SELECT COALESCE(json_extract(settings_json,'$.region'),'UNK') AS reg,
                           COALESCE(dataset_id,'unknown') AS ds,
                           COUNT(*) AS total_7d,
                           SUM(CASE WHEN outcome IN ('PASSED','SUBMITTED','ACCEPTED') THEN 1 ELSE 0 END) AS passed_7d,
                           SUM(CASE WHEN outcome='NEAR_MISS' THEN 1 ELSE 0 END) AS nm_7d,
                           ROUND(MAX(COALESCE(sharpe,0.0)),2) AS max_sh_7d,
                           SUM(CASE WHEN updated_at >= datetime('now', '-24 hours') THEN 1 ELSE 0 END) AS total_24h,
                           SUM(CASE WHEN updated_at >= datetime('now', '-24 hours') AND outcome='NEAR_MISS' THEN 1 ELSE 0 END) AS nm_24h,
                           SUM(CASE WHEN updated_at >= datetime('now', '-24 hours') AND outcome IN ('PASSED','SUBMITTED','ACCEPTED') THEN 1 ELSE 0 END) AS passed_24h,
                           SUM(CASE WHEN updated_at >= datetime('now', '-24 hours') AND outcome='SUBMITTED' THEN 1 ELSE 0 END) AS sub_24h
                    FROM (
                        SELECT settings_json, dataset_id, outcome, sharpe, updated_at
                        FROM funnel_reference_db
                        WHERE updated_at >= datetime('now', '-7 days')
                        ORDER BY updated_at DESC
                        LIMIT 8000
                    )
                    GROUP BY 1, 2
                    ORDER BY total_7d DESC
                    """
                ).fetchall()
                reg_agg_24h: dict[str, dict[str, int]] = {}
                for reg, ds, tot, pas, nm, msh, t24, nm24, p24, s24 in rows_combined:
                    reg_s = str(reg)
                    tot_i = int(tot or 0)
                    pas_i = int(pas or 0)
                    if len(dataset_heatmap_7d) < 16:
                        dataset_heatmap_7d.append(
                            {
                                "region": reg_s,
                                "dataset_id": str(ds),
                                "total": tot_i,
                                "passed": pas_i,
                                "near_miss": int(nm or 0),
                                "pass_rate_pct": round(100.0 * pas_i / max(1, tot_i), 2),
                                "max_sharpe": float(msh or 0.0),
                            }
                        )
                    t24_i = int(t24 or 0)
                    if t24_i > 0:
                        cur_r = reg_agg_24h.setdefault(reg_s, {"total": 0, "near_miss": 0, "passed": 0, "submitted": 0})
                        cur_r["total"] += t24_i
                        cur_r["near_miss"] += int(nm24 or 0)
                        cur_r["passed"] += int(p24 or 0)
                        cur_r["submitted"] += int(s24 or 0)
                for reg_s, agg in sorted(reg_agg_24h.items(), key=lambda kv: -kv[1]["total"])[:12]:
                    region_funnel_24h.append(
                        {
                            "region": reg_s,
                            "total": agg["total"],
                            "near_miss": agg["near_miss"],
                            "passed": agg["passed"],
                            "submitted": agg["submitted"],
                        }
                    )
                if completed_24h == 0 and region_funnel_24h:
                    completed_24h = sum(x["total"] for x in region_funnel_24h)
                if near_miss_24h == 0 and region_funnel_24h:
                    near_miss_24h = sum(x["near_miss"] for x in region_funnel_24h)
                if accepted_24h == 0 and region_funnel_24h:
                    accepted_24h = sum(x["passed"] for x in region_funnel_24h)
                if submitted_24h == 0 and region_funnel_24h:
                    submitted_24h = sum(x["submitted"] for x in region_funnel_24h)
            except Exception as exc:
                _logger.debug("get_brain_forensics SQLite warning: %s", exc)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception as c_exc:
                        _logger.debug("get_brain_forensics close warning: %s", c_exc)

        base_m = max(1, mined_24h, completed_24h)
        funnel_24h = {
            "mined": mined_24h,
            "completed": completed_24h,
            "near_miss": near_miss_24h,
            "stage2_promoted": stage2_24h,
            "accepted": accepted_24h,
            "submitted": submitted_24h,
            "complete_rate_pct": round(100.0 * completed_24h / base_m, 1),
            "near_miss_rate_pct": round(100.0 * near_miss_24h / max(1, completed_24h), 1),
            "accept_rate_pct": round(100.0 * accepted_24h / max(1, completed_24h), 2),
        }
        fb_state: dict[str, Any] = {}
        try:
            fb_p = dp / "continuous_feedback_state.json"
            if fb_p.is_file():
                raw_fb = json.loads(fb_p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(raw_fb, dict):
                    fb_state = raw_fb
        except Exception as exc:
            _logger.debug("get_brain_forensics continuous_feedback read warning: %s", exc)
        fb_brain = fb_state.get("brain") if isinstance(fb_state.get("brain"), dict) else {}
        fb_updated = str(fb_state.get("updated_at_utc") or "")

        sur_path = state_dir / "models" / "brain_surrogate_prescreener.pkl"
        sur_info: dict[str, Any] = {
            "active": False,
            "path": str(sur_path),
            "size_kb": 0.0,
            "updated_at_utc": "",
            "pass_auc": fb_brain.get("pass_auc"),
            "corr_auc": fb_brain.get("corr_auc"),
            "recommended_corr_threshold": fb_brain.get("recommended_corr_threshold"),
            "val_corr_recall": fb_brain.get("val_corr_recall"),
            "val_pass_fp_rate": fb_brain.get("val_pass_fp_rate"),
        }
        try:
            if sur_path.is_file():
                st_sur = sur_path.stat()
                sur_info.update({
                    "active": True,
                    "size_kb": round(st_sur.st_size / 1024.0, 1),
                    "updated_at_utc": datetime.fromtimestamp(st_sur.st_mtime, tz=timezone.utc).isoformat(),
                })
        except OSError as exc:
            _logger.debug("get_brain_forensics surrogate stat warning: %s", exc)

        srm_health: dict[str, Any] = {
            "circuit_breaker": {},
            "circuit_breaker_open_count": 0,
            "ev_queue_pending": 0,
            "ev_queue_negative": 0,
            "superalpha_baskets_count": 0,
        }
        try:
            cb_p = state_dir / "miner_circuit_breaker.json"
            if cb_p.is_file():
                cb_raw = json.loads(cb_p.read_text(encoding="utf-8", errors="ignore"))
                subs = cb_raw.get("submodules") if isinstance(cb_raw, dict) else {}
                if isinstance(subs, dict):
                    srm_health["circuit_breaker"] = subs
                    srm_health["circuit_breaker_open_count"] = sum(
                        1 for v in subs.values() if isinstance(v, dict) and str(v.get("status") or "").upper() == "OPEN"
                    )
        except Exception as cb_exc:
            _logger.debug("get_brain_forensics circuit_breaker read warning: %s", cb_exc)
        try:
            evq_p = state_dir / "ev_priority_queue.db"
            if evq_p.is_file():
                ev_conn = _sq3.connect(f"file:{evq_p.as_posix()}?mode=ro", uri=True, timeout=2.0)
                try:
                    r_p = ev_conn.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'PENDING'").fetchone()
                    r_n = ev_conn.execute("SELECT COUNT(*) FROM negative_hypotheses").fetchone()
                    srm_health["ev_queue_pending"] = int(r_p[0] or 0) if r_p else 0
                    srm_health["ev_queue_negative"] = int(r_n[0] or 0) if r_n else 0
                    ev_cols = {str(r[1]) for r in ev_conn.execute("PRAGMA table_info(ev_priority_queue)").fetchall()}
                    if "popped_at_utc" in ev_cols:
                        c_1h = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
                        c_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
                        r_p1 = ev_conn.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'POPPED' AND popped_at_utc >= ?", (c_1h,)).fetchone()
                        r_p24 = ev_conn.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'POPPED' AND popped_at_utc >= ?", (c_24h,)).fetchone()
                        r_last = ev_conn.execute("SELECT MAX(popped_at_utc) FROM ev_priority_queue WHERE status = 'POPPED'").fetchone()
                        p1 = int(r_p1[0] or 0) if r_p1 else 0
                        p24 = int(r_p24[0] or 0) if r_p24 else 0
                        srm_health["ev_queue_popped_1h"] = p1
                        srm_health["ev_queue_popped_24h"] = p24
                        srm_health["ev_queue_drain_per_hour"] = float(p1) if p1 > 0 else round(p24 / 24.0, 2)
                        srm_health["ev_queue_last_popped_at_utc"] = str((r_last[0] if r_last else "") or "")
                    srm_health["ev_queue_starved"] = bool(srm_health["ev_queue_pending"] == 0)
                finally:
                    ev_conn.close()
        except Exception as ev_exc:
            _logger.debug("get_brain_forensics ev_priority_queue read warning: %s", ev_exc)
        try:
            sa_p = dp / "superalpha_basket_candidates.json"
            if sa_p.is_file():
                sa_raw = json.loads(sa_p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(sa_raw, dict):
                    srm_health["superalpha_baskets_count"] = len(sa_raw.get("baskets") or [])
                    srm_health["superalpha_ready_count"] = int(sa_raw.get("ready_cohort_count") or 0)
        except Exception as sa_exc:
            _logger.debug("get_brain_forensics superalpha read warning: %s", sa_exc)
        srm_health["system"] = self.get_srm_system_health()
        _sur_meta: dict[str, Any] = {}
        try:
            sm_p = sur_path.with_suffix(".json")
            if sm_p.is_file():
                _sm_raw = json.loads(sm_p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(_sm_raw, dict):
                    _sur_meta = _sm_raw
        except Exception as _sm_exc:
            _logger.debug("get_brain_forensics surrogate meta read warning: %s", _sm_exc)
        _sess_st = bps.get("miner_stats") if isinstance(bps.get("miner_stats"), dict) else {}
        _cum_tot = (bps.get("miner_stats_cumulative") or {}).get("totals") if isinstance(bps.get("miner_stats_cumulative"), dict) else {}
        if int(completed_24h or 0) > 0:
            _d_done = int(completed_24h)
            _d_acc = int(accepted_24h or 0)
        elif _sess_st and _sess_st.get("completed") is not None:
            _d_done = int(_safe_finite_float(_sess_st.get("completed")) or 0)
            _d_acc = int(_safe_finite_float(_sess_st.get("accepted")) or 0)
        else:
            _d_done = int(_safe_finite_float((_cum_tot or {}).get("completed")) or 0)
            _d_acc = int(_safe_finite_float((_cum_tot or {}).get("accepted")) or 0)

        payload_out = {
            "success": True,
            "daily_accepted_zero_alert": bool(_d_done >= 50 and _d_acc == 0),
            "daily_completed_total": _d_done,
            "daily_accepted_total": _d_acc,
            "pyramid_filled": int(pyr_raw.get("filled_pyramids") or sum(1 for c in pyramid_matrix if c["filled"])),
            "pyramid_total": int(pyr_raw.get("total_blueprint_pyramids") or len(pyramid_matrix) or 31),
            "pyramid_matrix": pyramid_matrix,
            "failure_codes_7d": dict(sorted(failure_codes_7d.items(), key=lambda kv: -int(kv[1] or 0))[:12]),
            "dataset_heatmap_7d": dataset_heatmap_7d,
            "region_funnel_24h": region_funnel_24h,
            "funnel_24h": funnel_24h,
            "surrogate_model": sur_info,
            "srm_health": srm_health,
            "continuous_feedback": {
                "updated_at_utc": fb_updated,
                "recommended_corr_threshold": fb_brain.get("recommended_corr_threshold", _sur_meta.get("recommended_corr_threshold")),
                "pass_auc": fb_brain.get("pass_auc", _sur_meta.get("pass_auc")),
                "pass_brier": fb_brain.get("pass_brier", _sur_meta.get("pass_brier")),
                "pass_ece": fb_brain.get("pass_ece", _sur_meta.get("pass_ece")),
                "pass_p_at_20": fb_brain.get("pass_p_at_20", _sur_meta.get("pass_p_at_20")),
                "corr_auc": fb_brain.get("corr_auc", _sur_meta.get("corr_auc")),
                "corr_brier": fb_brain.get("corr_brier", _sur_meta.get("corr_brier")),
                "corr_ece": fb_brain.get("corr_ece", _sur_meta.get("corr_ece")),
                "corr_p_at_20": fb_brain.get("corr_p_at_20", _sur_meta.get("corr_p_at_20")),
                "corr_model_conditional": bool(fb_brain.get("corr_model_conditional", _sur_meta.get("corr_model_conditional", False))),
                "val_corr_recall": fb_brain.get("val_corr_recall", (_sur_meta.get("corr_calibration") or {}).get("val_corr_recall")),
                "val_pass_fp_rate": fb_brain.get("val_pass_fp_rate", (_sur_meta.get("corr_calibration") or {}).get("val_pass_fp_rate")),
                "cooled_down_regions": list(fb_brain.get("cooled_down_regions") or []),
                "cooled_down_region_delays": list(fb_brain.get("cooled_down_region_delays") or []),
                "usa_d0_exempt_from_cooldown": bool(fb_brain.get("usa_d0_exempt_from_cooldown", False)),
                "post_mortem_repair": dict(fb_brain.get("post_mortem_repair") or {}) if isinstance(fb_brain.get("post_mortem_repair"), dict) else {},
                "whitespace_discovery": dict(fb_brain.get("whitespace_discovery") or {}) if isinstance(fb_brain.get("whitespace_discovery"), dict) else {},
            },
            "updated_at_taipei": str(bps.get("updated_at_taipei") or ""),
        }
        with self._TELEMETRY_CACHE_LOCK:
            self._TELEMETRY_TTL_CACHE[cache_key] = (time.monotonic(), 0.0, payload_out)
        return dict(payload_out)

    def get_crypto_portfolio_overview(self, *, force_refresh: bool = False, cache_ttl_sec: float | None = None) -> dict[str, Any]:
        import sqlite3 as _sq3

        base = Path(getattr(self, "base_dir", Path(__file__).resolve().parents[1]))
        dp = base / "data_persistence"
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
        db_p = state_dir / "system_state.db"
        ap_p = dp / "approved_crypto_profiles.json"
        cr_p = dp / "crypto_strategy_correlation.json"
        ps_p = dp / "crypto_pnl_status.json"
        fb_p = dp / "continuous_feedback_state.json"
        eff_ttl = (0.0 if os.getenv("PYTEST_CURRENT_TEST") else 15.0) if cache_ttl_sec is None else float(cache_ttl_sec)
        cache_key = f"crypto_overview|{base.resolve()}|{state_dir.resolve()}"
        now_m = time.monotonic()
        if not force_refresh and eff_ttl > 0.0:
            with self._TELEMETRY_CACHE_LOCK:
                hit = self._TELEMETRY_TTL_CACHE.get(cache_key)
                if hit is not None and (now_m - hit[0]) < eff_ttl:
                    return dict(hit[2])

        approved: dict[str, Any] = {}
        try:
            ap_p = dp / "approved_crypto_profiles.json"
            if ap_p.is_file():
                approved = json.loads(ap_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_crypto_portfolio_overview approved read warning: %s", exc)

        corr: dict[str, Any] = {}
        try:
            cr_p = dp / "crypto_strategy_correlation.json"
            if cr_p.is_file():
                corr = json.loads(cr_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_crypto_portfolio_overview corr read warning: %s", exc)

        pnl_st: dict[str, Any] = {}
        try:
            ps_p = dp / "crypto_pnl_status.json"
            if ps_p.is_file():
                pnl_st = json.loads(ps_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_crypto_portfolio_overview pnl read warning: %s", exc)

        hb_raw: dict[str, Any] = {}
        try:
            hb_p = self._resolve_freshest_snapshot("crypto_bot_heartbeat.json", data_dir=dp)
            if hb_p.is_file():
                hb_raw = json.loads(hb_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            _logger.debug("get_crypto_portfolio_overview hb read warning: %s", exc)

        recon = dict(pnl_st.get("reconciliation") or {})
        live_mismatches = int(recon.get("partial_fill_qty_mismatches") or 0)
        reconciled_partial_fills = int(recon.get("reconciled_partial_fills_count") or 0)
        booked_funding = 0.0
        if db_p.is_file():
            self._ensure_telemetry_indexes(db_p, "crypto")
            conn = None
            try:
                conn = _sq3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=2.0)
                has_log = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ledger_reconciliation_log'"
                ).fetchone()
                reconciled_oids: set[str] = set()
                if has_log:
                    bf_r = conn.execute(
                        "SELECT COALESCE(SUM(CAST(json_extract(details_json, '$.funding_delta_usdt') AS REAL)), 0.0) FROM ledger_reconciliation_log WHERE action='BACKFILL_FUNDING'"
                    ).fetchone()
                    booked_funding = round(float((bf_r[0] if bf_r else 0.0) or 0.0), 4)
                    rec_rows = conn.execute(
                        "SELECT exchange_order_id FROM ledger_reconciliation_log WHERE action='MARK_PARTIALLY_FILLED' AND exchange_order_id IS NOT NULL"
                    ).fetchall()
                    reconciled_oids = {str(r[0] or "").strip() for r in rec_rows if str(r[0] or "").strip()}
                mm_rows = conn.execute(
                    """
                    SELECT o.exchange_order_id, UPPER(COALESCE(o.status, '')), UPPER(COALESCE(i.state, ''))
                    FROM orders o
                    INNER JOIN idempotent_orders i ON o.exchange_order_id = i.exchange_order_id
                    WHERE o.exchange_order_id IS NOT NULL AND o.exchange_order_id != ''
                      AND i.amount IS NOT NULL AND o.amount IS NOT NULL
                      AND ABS(o.amount - i.amount) > 1e-6
                    """
                ).fetchall()
                live_mismatches = 0
                rec_cnt = 0
                for oid_raw, o_st, i_st in mm_rows:
                    oid = str(oid_raw or "").strip()
                    if (o_st == "PARTIALLY_FILLED" and i_st == "PARTIALLY_FILLED") or (oid and oid in reconciled_oids):
                        rec_cnt += 1
                    else:
                        live_mismatches += 1
                reconciled_partial_fills = max(reconciled_partial_fills, rec_cnt)
            except Exception as exc:
                _logger.debug("get_crypto_portfolio_overview sqlite check warning: %s", exc)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception as c_exc:
                        _logger.debug("get_crypto_portfolio_overview close warning: %s", c_exc)

        fb_state: dict[str, Any] = {}
        try:
            fb_p = dp / "continuous_feedback_state.json"
            if fb_p.is_file():
                raw_fb = json.loads(fb_p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(raw_fb, dict):
                    fb_state = raw_fb
        except Exception as exc:
            _logger.debug("get_crypto_portfolio_overview continuous_feedback read warning: %s", exc)
        fb_crypto = fb_state.get("crypto") if isinstance(fb_state.get("crypto"), dict) else {}

        exec_drift: dict[str, Any] = {
            "matched_orders": 0,
            "avg_fee_bps": 0.0,
            "is_mean_bps": 0.0,
            "is_p95_bps": 0.0,
            "alerts": [],
        }
        try:
            dr_p = dp / "execution_drift_report.json"
            if dr_p.is_file():
                dr_raw = json.loads(dr_p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(dr_raw, dict):
                    is_top = dr_raw.get("implementation_shortfall") if isinstance(dr_raw.get("implementation_shortfall"), dict) else {}
                    is_sub = is_top.get("implementation_shortfall") if isinstance(is_top.get("implementation_shortfall"), dict) else {}
                    exec_drift = {
                        "matched_orders": int(is_top.get("matched_orders") or 0),
                        "nonzero_drift_orders": int(is_top.get("nonzero_drift_orders") or 0),
                        "avg_fee_bps": float(is_top.get("avg_fee_bps") or 0.0),
                        "is_mean_bps": float(is_sub.get("mean_bps") or 0.0),
                        "is_p95_bps": float(is_sub.get("p95_bps") or 0.0),
                        "total_exec_drag_bps": float(is_top.get("total_exec_drag_bps") or 0.0),
                        "by_order_type": dict(is_top.get("by_order_type") or {}),
                        "alerts": list(is_top.get("alerts") or []),
                        "updated_at_utc": str(is_top.get("updated_at_utc") or dr_raw.get("updated_at_utc") or ""),
                    }
        except Exception as dr_exc:
            _logger.debug("get_crypto_portfolio_overview execution_drift read warning: %s", dr_exc)

        profiles = list(approved.get("profiles") or [])
        monitored_syms = {str(p.get("symbol") or "").upper().replace("/", "") for p in profiles if isinstance(p, dict)}
        ex_open_pos = list(((pnl_st.get("exchange") or {}).get("open_positions") or [])) if isinstance(pnl_st.get("exchange"), dict) else []
        orphan_syms: list[str] = []
        orphan_notional = 0.0
        for _op in ex_open_pos:
            if not isinstance(_op, dict):
                continue
            _osym = str(_op.get("symbol") or "").upper().replace("/", "").split(":")[0]
            if _osym and monitored_syms and _osym not in monitored_syms:
                orphan_syms.append(str(_op.get("symbol") or _osym))
                _sz = abs(_safe_finite_float(_op.get("size") or _op.get("contracts")) or 0.0)
                _px = _safe_finite_float(_op.get("mark_price") or _op.get("entry_price")) or 0.0
                orphan_notional += _sz * _px
        cont_reb: list[dict[str, Any]] = []
        for _sr in (hb_raw.get("symbols") or []):
            if not isinstance(_sr, dict):
                continue
            if str(_sr.get("strategy_execution_mode") or "").upper() == "CONTINUOUS_REBALANCE_MAKER" or ("target_weight" in _sr):
                cont_reb.append({
                    "symbol": str(_sr.get("symbol") or ""),
                    "strategy": str(_sr.get("strategy") or ""),
                    "strategy_execution_mode": str(_sr.get("strategy_execution_mode") or ""),
                    "current_weight": _sr.get("current_weight"),
                    "target_weight": _sr.get("target_weight"),
                    "delta_weight": _sr.get("delta_weight"),
                    "deadband": _sr.get("deadband"),
                    "last_rebalance_action": str(_sr.get("last_rebalance_action") or ""),
                    "emergency_stop_pct": _sr.get("emergency_stop_pct"),
                })
        _pnl_st_raw = pnl_st if isinstance(pnl_st, dict) else {}
        _hb_raw = hb_raw if isinstance(hb_raw, dict) else {}
        _lat_bd = _hb_raw.get("latency_breakdown_ms") if isinstance(_hb_raw.get("latency_breakdown_ms"), dict) else {}
        _eq_raw = _hb_raw.get("execution_quality") if isinstance(_hb_raw.get("execution_quality"), dict) else {}
        payload_out = {
            "success": True,
            "live_order_entry_approved": bool(approved.get("live_order_entry_approved", False)),
            "whitelist_count": len(profiles),
            "whitelist_profiles": profiles,
            "pairwise_correlation": corr.get("pairwise_correlation") or {},
            "portfolio_summary": corr.get("portfolio_summary") or {},
            "execution_drift": exec_drift,
            "post_p596_cohort": dict(_pnl_st_raw.get("post_p596_cohort") or {}),
            "cycle_latency_ms": _hb_raw.get("cycle_latency_ms"),
            "fetch_ms": _lat_bd.get("fetch_ms", _hb_raw.get("fetch_ms")),
            "compute_ms": _lat_bd.get("compute_ms", _hb_raw.get("compute_ms")),
            "exec_ms": _lat_bd.get("exec_ms", _hb_raw.get("exec_ms")),
            "ioc_fills": _eq_raw.get("ioc_fills", _hb_raw.get("ioc_fills")),
            "continuous_rebalance": cont_reb,
            "orphan_positions": {
                "orphan_count": len(orphan_syms),
                "orphan_notional_usdt": round(orphan_notional, 2),
                "orphan_symbols": orphan_syms,
            },
            "continuous_feedback": {
                "updated_at_utc": str(fb_state.get("updated_at_utc") or ""),
                "symbol_risk_multipliers": dict(fb_crypto.get("symbol_risk_multipliers") or {}),
                "risk_parity_symbol_weights": dict(fb_crypto.get("risk_parity_symbol_weights") or {}),
                "hrp_weights": dict(fb_crypto.get("hrp_weights") or {}),
                "vol_regime_scale": fb_crypto.get("vol_regime_scale"),
                "portfolio_sharpe": fb_crypto.get("portfolio_sharpe"),
                "portfolio_sharpe_2x": fb_crypto.get("portfolio_sharpe_2x"),
                "portfolio_max_dd_pct": fb_crypto.get("portfolio_max_dd_pct"),
                "daily_corr": fb_crypto.get("daily_corr"),
                "orthogonal_research_verdict": str(fb_crypto.get("orthogonal_research_verdict") or ""),
                "leg3_shadow": dict(fb_crypto.get("leg3_shadow") or {}) if isinstance(fb_crypto.get("leg3_shadow"), dict) else {},
            },
            "reconciliation": {
                "in_sync": live_mismatches == 0,
                "partial_fill_qty_mismatches": live_mismatches,
                "reconciled_partial_fills_count": reconciled_partial_fills,
                "sqlite_realized_usdt": recon.get("sqlite_clean_realized_pnl_usdt"),
                "reconciliation_adjustment_usdt": recon.get("reconciliation_adjustment_usdt", 0.0),
                "adjusted_realized_pnl_usdt": (
                    recon.get("sqlite_adjusted_realized_pnl_usdt")
                    if recon.get("sqlite_adjusted_realized_pnl_usdt") is not None
                    else recon.get("adjusted_realized_pnl_usdt")
                ),
                "sqlite_fees_usdt": recon.get("sqlite_clean_fees_usdt"),
                "exchange_net_usdt": recon.get("exchange_recent_net_usdt"),
                "exchange_funding_usdt": recon.get("exchange_recent_funding_usdt"),
                "booked_funding_usdt": booked_funding,
                "exchange_window": int(recon.get("exchange_records_window") or 0),
                "window_scope_note": str(recon.get("window_scope_note") or ""),
            },
            "pnl_attribution": dict(pnl_st.get("pnl_attribution") or {}) if isinstance(pnl_st.get("pnl_attribution"), dict) else {},
            "regime_allocation": dict(hb_raw.get("regime_allocation") or {}) if isinstance(hb_raw, dict) and isinstance(hb_raw.get("regime_allocation"), dict) else {},
            "updated_at_taipei": str(pnl_st.get("updated_at_taipei") or approved.get("generated_at_taipei") or ""),
        }
        with self._TELEMETRY_CACHE_LOCK:
            self._TELEMETRY_TTL_CACHE[cache_key] = (time.monotonic(), 0.0, payload_out)
        return dict(payload_out)


TelemetryReader = TelemetryReaderMixin
