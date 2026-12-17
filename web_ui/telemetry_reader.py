"""SQLite persistence & trading/Taiwan-stock telemetry reader mixin for QuantAppContext."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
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
    return resolve_sqlite_path(
        "STATE_DB_PATH",
        "system_state.db",
        os.path.join(data_dir, "system_state.db"),
    )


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
