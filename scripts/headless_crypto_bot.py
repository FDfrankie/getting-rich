#!/usr/bin/env python3
"""Standalone Zero-UI Headless Multi-Symbol Crypto Trading Runner.

Runs `MultiSymbolBotManager` in the background without starting `web_ui`,
and writes an atomic PnL snapshot to `data_persistence/crypto_pnl_status.json`
on every cycle so the user can check profit/loss anytime without a browser.
"""
from __future__ import annotations

import argparse
import json
import logging
_logger = logging.getLogger(__name__)
import logging.handlers
import math
import os
import faulthandler
import sys
import threading
from pathlib import Path

def _resolve_runtime_log_dir() -> Path:
    """Resolve local runtime log directory outside Google Drive sync folder."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        import tempfile as _tf_mod
        return Path(_tf_mod.gettempdir()) / "quant_pytest_runtime"
    rt_env = os.getenv("QUANT_LOCAL_RUNTIME_DIR", "").strip()
    if rt_env:
        return Path(rt_env) / "logs"
    if os.name == "nt":
        return Path(r"C:\quant_envs\runtime") / "logs"
    return Path(__file__).resolve().parent.parent / "data_persistence"


_CRASH_LOG_FH = None
try:
    import tempfile as _tf_mod
    _crash_log_path = (
        Path(_tf_mod.gettempdir()) / "crypto_bot_crash_pytest.log"
        if os.getenv("PYTEST_CURRENT_TEST")
        else (_resolve_runtime_log_dir() / "crypto_bot_crash.log")
    )
    _crash_log_path.parent.mkdir(parents=True, exist_ok=True)
    _CRASH_LOG_FH = open(_crash_log_path, "a", encoding="utf-8")
    faulthandler.enable(file=_CRASH_LOG_FH, all_threads=True)
except Exception as _fh_exc:
    sys.stderr.write(f"[HeadlessCryptoBot] faulthandler file setup failed: {_fh_exc}\n")
    faulthandler.enable()
import time
from datetime import datetime, timezone
from typing import Any


class _FlushingRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def doRollover(self) -> None:
        _log_guard = "P662_CRYPTO_BOT_ROLLOVER_GUARD"
        _ = _log_guard
        try:
            super().doRollover()
        except (PermissionError, OSError):
            pass

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if getattr(self, "stream", None) is not None and not getattr(self.stream, "closed", False):
            try:
                self.flush()
            except OSError:
                pass


def configure_crypto_bot_logger(log_path: str | Path | None = None) -> logging.Logger:
    import tempfile
    log = logging.getLogger("HeadlessCryptoBot")
    log.setLevel(logging.INFO)
    log.propagate = False
    if os.getenv("PYTEST_CURRENT_TEST"):
        if not any(isinstance(h, logging.NullHandler) for h in log.handlers):
            log.addHandler(logging.NullHandler())
        if log_path is None:
            return log
    target = Path(log_path) if log_path else (_resolve_runtime_log_dir() / "headless_crypto_bot.log")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        target = Path(tempfile.gettempdir()) / "antigravity_quant_runtime" / "headless_crypto_bot.log"
        target.parent.mkdir(parents=True, exist_ok=True)
    norm_target = os.path.normcase(os.path.abspath(str(target)))
    if not any(
        isinstance(h, logging.handlers.RotatingFileHandler)
        and os.path.normcase(os.path.abspath(getattr(h, "baseFilename", ""))) == norm_target
        for h in log.handlers
    ):
        try:
            handler = _FlushingRotatingFileHandler(
                str(target),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "antigravity_quant_runtime" / "headless_crypto_bot.log"
            fallback.parent.mkdir(parents=True, exist_ok=True)
            handler = _FlushingRotatingFileHandler(
                str(fallback),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        log.addHandler(handler)
    return log


def _emit_log(bot_logger: logging.Logger, level: str, msg: str) -> None:
    """Emit message once via file logger (or stdout fallback when no file handler exists)."""
    has_file = any(isinstance(h, logging.FileHandler) for h in getattr(bot_logger, "handlers", []))
    log_fn = getattr(bot_logger, level, bot_logger.info)
    log_fn(msg)
    if not has_file:
        print(msg, flush=True)


def load_approved_crypto_profiles(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load non-REJECT crypto profiles from data_persistence/approved_crypto_profiles.json."""
    target = Path(path) if path else (BASE_DIR / "data_persistence" / "approved_crypto_profiles.json")
    if not target.exists():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as _json_exc:
        logging.getLogger("HeadlessCryptoBot").warning("Failed loading approved crypto profiles from %s: %s", target, _json_exc)
        return []
    rows = raw.get("profiles") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return []
    return [
        dict(r)
        for r in rows
        if isinstance(r, dict) and str(r.get("verdict") or "").strip().upper() in ("PROMOTE", "PAPER_ONLY")
    ]

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception as _reconf_exc:
            logging.getLogger("HeadlessCryptoBot").debug("Stream reconfigure skipped: %s", _reconf_exc)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(BASE_DIR, override=False)
except ImportError as _env_exc:
    logging.getLogger("HeadlessCryptoBot").debug("env_loader unavailable: %s", _env_exc)

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, parse_configured_symbols
from crypto_trading.settings import TradingMode, get_settings


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    from quant_core.io_utils import atomic_write_json

    atomic_write_json(path, payload, indent=2, ensure_ascii=False, trailing_newline=False, max_retries=4)


def acquire_single_instance_lock(lock_path: str | Path | None = None) -> Any:
    """Acquire an exclusive non-blocking OS file lock (msvcrt.locking / fcntl.flock)."""
    if lock_path is not None:
        lp = Path(lock_path)
    else:
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or (BASE_DIR / "data_persistence"))
        lp = state_dir / "crypto_bot_heartbeat.lock"
    lp.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lp, "a+", encoding="utf-8")
    try:
        fh.seek(0)
        if fh.read(1) == "":
            fh.write(" ")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        return fh
    except Exception as exc:
        try:
            fh.close()
        except Exception as _close_exc:
            logging.getLogger("HeadlessCryptoBot").debug("Lock handle close failed: %s", _close_exc)
        raise RuntimeError(f"Another HeadlessCryptoBot instance holds lock {lp}: {exc}") from exc


def release_single_instance_lock(lock_fh: Any) -> None:
    """Release OS file lock acquired by acquire_single_instance_lock."""
    if lock_fh is None:
        return
    lp_name = getattr(lock_fh, "name", None)
    try:
        lock_fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logging.getLogger("HeadlessCryptoBot").debug("Lock release warning: %s", exc)
    finally:
        try:
            lock_fh.close()
        except Exception as exc:
            logging.getLogger("HeadlessCryptoBot").debug("Lock close warning: %s", exc)


def evaluate_microstructure_entry_guard(
    *,
    expected_edge_bps: float,
    round_trip_fee_bps: float = 4.0,
    min_edge_to_fee_ratio: float = 3.0,
    funding_rate_8h: float = 0.0,
    proposed_side: str = "LONG",
    max_adverse_funding_8h: float = 0.0005,
    seconds_since_last_close: float = 9999.0,
    min_cooldown_sec: float = 180.0,
) -> tuple[bool, str]:
    """P60 (V107-V108 A69/A77/A84): Block fee-bleeding churn and adverse funding-carry entries."""
    _entry_guard = "P662_MICROSTRUCTURE_ENTRY_FAIL_CLOSED"
    _ = _entry_guard

    def _to_finite(val: Any) -> float | None:
        if isinstance(val, bool) or val is None:
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    sec_since = _to_finite(seconds_since_last_close)
    min_cd = _to_finite(min_cooldown_sec)
    if sec_since is None or min_cd is None or min_cd < 0.0:
        return False, "NON_FINITE_COOLDOWN"
    if sec_since < min_cd:
        return False, f"COOLDOWN_ACTIVE:{sec_since:.0f}s<{min_cd:.0f}s"

    edge_v = _to_finite(expected_edge_bps)
    fee_v = _to_finite(round_trip_fee_bps)
    ratio_v = _to_finite(min_edge_to_fee_ratio)
    if edge_v is None or fee_v is None or ratio_v is None or fee_v < 0.0 or ratio_v < 0.0:
        return False, "NON_FINITE_EDGE_OR_FEE"
    min_req_bps = max(0.0, fee_v * ratio_v)
    if edge_v < min_req_bps:
        return False, f"EDGE_BELOW_FEE_FLOOR:{edge_v:.1f}bps<{min_req_bps:.1f}bps"

    fund_v = _to_finite(funding_rate_8h)
    max_adv = _to_finite(max_adverse_funding_8h)
    if fund_v is None or max_adv is None or max_adv < 0.0:
        return False, "NON_FINITE_FUNDING_RATE"

    side_u = str(proposed_side or "").strip().upper()
    if side_u == "BUY":
        side_u = "LONG"
    elif side_u == "SELL":
        side_u = "SHORT"
    if side_u not in ("LONG", "SHORT"):
        return False, f"INVALID_SIDE:{side_u or 'EMPTY'}"
    if side_u == "LONG" and fund_v > max_adv:
        return False, f"ADVERSE_LONG_FUNDING:{fund_v:.5f}"
    if side_u == "SHORT" and fund_v < -max_adv:
        return False, f"ADVERSE_SHORT_FUNDING:{fund_v:.5f}"
    return True, "OK"


def build_pnl_snapshot(
    manager: MultiSymbolBotManager,
    *,
    initial_total_equity: float,
    cycle: int,
    trading_mode: str,
    exchange_equity_usdt: float | None = None,
) -> dict[str, Any]:
    rows = manager.status_summary()
    total_equity = 0.0
    per_symbol: list[dict[str, Any]] = []
    for row in rows:
        sym = str(row.get("symbol") or "")
        bal = float(row.get("balance_usdt") or 0.0)
        pos = float(row.get("position") or 0.0)
        entry = float(row.get("entry_price") or 0.0)
        eq = float(row["equity_usdt"]) if row.get("equity_usdt") is not None else bal
        total_equity += eq
        bot = getattr(manager, "bots", {}).get(sym) if hasattr(manager, "bots") else None
        pstate = getattr(bot, "_pyramid_state", None) if bot is not None else None
        _reb_state = getattr(bot, "_last_rebalance_state", None) if bot is not None else None
        _sym_entry: dict[str, Any] = {
                "symbol": sym,
                "strategy": str(row.get("strategy") or ""),
                "strategy_execution_mode": str(getattr(bot, "strategy_execution_mode", "") or ""),
                "position_side": str(row.get("position_side") or "FLAT"),
                "position": round(pos, 6),
                "entry_price": round(entry, 4),
                "balance_usdt": round(bal, 2),
                "equity_usdt": round(eq, 2),
                "active_stop_loss": round(float(getattr(bot, "active_stop_loss", 0.0) or 0.0), 4),
                "active_take_profit": round(float(getattr(bot, "active_take_profit", 0.0) or 0.0), 4),
                "entry_fee_usdt": round(float(getattr(bot, "entry_fee_usdt", 0.0) or 0.0), 4),
                "partial_tp_taken": bool(getattr(bot, "partial_tp_taken", False)),
                "pyramided": bool(getattr(bot, "pyramided", False)),
                "pyramid_managed_stop": bool(getattr(bot, "pyramid_managed_stop", False)),
                "pyramid_level": int(getattr(bot, "pyramid_level", getattr(pstate, "level", 0)) or 0),
                "pyramid_last_trigger_px": round(float(getattr(bot, "pyramid_last_trigger_px", getattr(pstate, "last_trigger_px", 0.0)) or 0.0), 4),
                "pyramid_initial_equity": round(float(getattr(bot, "pyramid_initial_equity", getattr(pstate, "initial_equity", 0.0)) or 0.0), 2),
                "peak_favorable_px": round(float(getattr(bot, "_peak_favorable_px", getattr(pstate, "peak_favorable_px", 0.0)) or 0.0), 4),
                "base_qty": round(float(getattr(pstate, "base_qty", 0.0) or 0.0), 6),
                "addon_qty": round(float(getattr(pstate, "addon_qty", 0.0) or 0.0), 6),
                "latched_addon_sl": round(float(getattr(pstate, "latched_addon_sl", 0.0) or 0.0), 4),
                "latched_base_sl": round(float(getattr(pstate, "latched_base_sl", 0.0) or 0.0), 4),
                "bars_held": int(getattr(bot, "_bars_held", 0) or 0),
                "entry_bar_ts": (lambda _v: None if _v is None else (_v.isoformat() if (isinstance(_v, datetime) or hasattr(_v, "to_pydatetime")) and isinstance(_v.isoformat(), str) else (_v if (not isinstance(_v, bool) and isinstance(_v, (int, float, str))) else (True if isinstance(_v, bool) and _v is True else (False if _v is False else None)))))(getattr(bot, "_entry_bar_ts", None)),
                "last_funding_slot": (lambda _v: None if (_v is None or isinstance(_v, bool)) else (int(_v) if isinstance(_v, (int, float)) else (_v if isinstance(_v, str) else None)))(getattr(bot, "_last_funding_slot", None)),
                "post_exit_cooldown": int(getattr(bot, "_post_exit_cooldown", 0) or 0),
                "locked_dir_until_reset": int(getattr(bot, "_locked_dir_until_reset", 0) or 0),
        }
        if isinstance(_reb_state, dict):
            for _rk in (
                "current_weight",
                "target_weight",
                "delta_weight",
                "deadband",
                "emergency_atr_mult",
                "emergency_stop_pct",
                "last_rebalance_action",
                "last_rebalance_reason",
                "pending_limit_order_id",
            ):
                if _rk in _reb_state:
                    _sym_entry[_rk] = _reb_state[_rk]
        per_symbol.append(_sym_entry)
    n_syms = max(1, len(per_symbol))
    if (
        exchange_equity_usdt is not None
        and float(exchange_equity_usdt) > 0.0
        and "LOCAL_PAPER" not in str(trading_mode).upper()
    ):
        total_equity = float(exchange_equity_usdt)
        pnl_usdt = total_equity - initial_total_equity
    elif n_syms > 1 and initial_total_equity > 0:
        if "LOCAL_PAPER" in str(trading_mode).upper():
            pnl_usdt = sum(float(r["equity_usdt"]) - initial_total_equity for r in per_symbol)
            total_equity = initial_total_equity + pnl_usdt
        else:
            shared_bal = sum(float(r["balance_usdt"]) for r in per_symbol) / n_syms
            total_unrealized = sum(float(r["equity_usdt"]) - float(r["balance_usdt"]) for r in per_symbol)
            total_equity = shared_bal + total_unrealized
            pnl_usdt = total_equity - initial_total_equity
    else:
        pnl_usdt = total_equity - initial_total_equity
    pnl_pct = (pnl_usdt / initial_total_equity * 100.0) if initial_total_equity > 0 else 0.0
    _eq_agg = {
        "maker_fills": 0,
        "taker_fills": 0,
        "ioc_fills": 0,
        "ioc_escalations": 0,
        "cancels": 0,
        "replaces": 0,
        "adverse_pauses": 0,
        "is_bps_sum": 0.0,
        "is_bps_count": 0,
        "maker_is_bps_sum": 0.0,
        "maker_is_bps_count": 0,
        "ioc_is_bps_sum": 0.0,
        "ioc_is_bps_count": 0,
    }
    _eq_last_urg = 0.0
    _eq_max_urg = 0.0
    for _bt_obj in (getattr(manager, "bots", None) or {}).values():
        _eq_st = getattr(_bt_obj, "_exec_quality_stats", None)
        if isinstance(_eq_st, dict):
            for _ek in ("maker_fills", "taker_fills", "ioc_fills", "ioc_escalations", "cancels", "replaces", "adverse_pauses", "is_bps_count", "maker_is_bps_count", "ioc_is_bps_count"):
                _eq_agg[_ek] += int(_eq_st.get(_ek, 0) or 0)
            for _sfk in ("is_bps_sum", "maker_is_bps_sum", "ioc_is_bps_sum"):
                _eq_agg[_sfk] += float(_eq_st.get(_sfk, 0.0) or 0.0)
            _u_last = float(_eq_st.get("last_urgency_bps", 0.0) or 0.0)
            _u_max = float(_eq_st.get("max_urgency_bps", 0.0) or 0.0)
            if _u_last > 0.0:
                _eq_last_urg = _u_last
            if _u_max > _eq_max_urg:
                _eq_max_urg = _u_max
    _eq_tot = _eq_agg["maker_fills"] + _eq_agg["taker_fills"]
    _mk_mean_is = round((_eq_agg["maker_is_bps_sum"] / _eq_agg["maker_is_bps_count"]) if _eq_agg["maker_is_bps_count"] > 0 else 0.0, 4)
    _ioc_mean_is = round((_eq_agg["ioc_is_bps_sum"] / _eq_agg["ioc_is_bps_count"]) if _eq_agg["ioc_is_bps_count"] > 0 else 0.0, 4)
    from crypto_trading.maker_execution_engine import is_urgency_ioc_enabled as _is_ioc_on
    _exec_quality_snap = {
        "maker_fills": _eq_agg["maker_fills"],
        "taker_fills": _eq_agg["taker_fills"],
        "ioc_fills": _eq_agg["ioc_fills"],
        "ioc_escalations": _eq_agg["ioc_escalations"],
        "urgency_ioc_enabled": _is_ioc_on(live_order_entry_approved=False),
        "last_urgency_bps": round(_eq_last_urg, 4),
        "max_urgency_bps": round(_eq_max_urg, 4),
        "maker_ratio_pct": round((_eq_agg["maker_fills"] / _eq_tot * 100.0) if _eq_tot > 0 else 0.0, 2),
        "cancels": _eq_agg["cancels"],
        "replaces": _eq_agg["replaces"],
        "adverse_pauses": _eq_agg["adverse_pauses"],
        "mean_is_bps": round((_eq_agg["is_bps_sum"] / _eq_agg["is_bps_count"]) if _eq_agg["is_bps_count"] > 0 else 0.0, 4),
        "maker_vs_ioc_is_bps": {
            "maker_mean_is_bps": _mk_mean_is,
            "ioc_mean_is_bps": _ioc_mean_is,
        },
    }
    _regime_alloc = getattr(manager, "_last_regime_allocation", None)
    _cyc_lat_ms = float(getattr(manager, "_last_cycle_latency_ms", 0.0) or 0.0)
    _lat_brk = getattr(manager, "_last_latency_breakdown_ms", None)
    return {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cycle": cycle,
        "trading_mode": trading_mode,
        "initial_equity_usdt": round(initial_total_equity, 2),
        "total_equity_usdt": round(total_equity, 2),
        "pnl_usdt": round(pnl_usdt, 2),
        "pnl_pct": round(pnl_pct, 4),
        "cycle_latency_ms": round(_cyc_lat_ms, 2),
        "latency_breakdown_ms": dict(_lat_brk) if isinstance(_lat_brk, dict) else {},
        "execution_quality": _exec_quality_snap,
        "regime_allocation": dict(_regime_alloc) if isinstance(_regime_alloc, dict) else {},
        "symbols": per_symbol,
    }


def restore_paper_state_from_heartbeat(
    manager: MultiSymbolBotManager,
    heartbeat_path: Path,
    trading_mode: str,
) -> float | None:
    """Restore per-symbol LOCAL_PAPER balances, open positions & stops across restarts."""
    if "LOCAL_PAPER" not in str(trading_mode).upper() or not heartbeat_path.exists():
        return None
    try:
        hb = json.loads(heartbeat_path.read_text(encoding="utf-8"))
    except Exception as _hb_exc:
        logging.getLogger("HeadlessCryptoBot").warning("Failed loading heartbeat %s: %s", heartbeat_path, _hb_exc)
        return None
    if not isinstance(hb, dict) or not isinstance(hb.get("symbols"), list):
        return None

    bots = getattr(manager, "bots", {})
    restored_any = False
    for row in hb["symbols"]:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or "")
        bot = bots.get(sym)
        if bot is None:
            continue
        bal = float(row.get("balance_usdt") or 0.0)
        if bal > 0.0:
            bot.balance_usdt = bal
        side = str(row.get("position_side") or "FLAT").upper()
        pos = float(row.get("position") or 0.0)
        entry = float(row.get("entry_price") or 0.0)
        if side in ("LONG", "SHORT") and pos > 0.0 and entry > 0.0:
            bot.position_side = side
            bot.position = pos
            bot.entry_price = entry
            _restored_sl = float(row.get("active_stop_loss") or 0.0)
            _is_cont_reb_paper = str(getattr(bot, "strategy_execution_mode", "") or row.get("strategy_execution_mode") or "").upper() == "CONTINUOUS_REBALANCE_MAKER"
            if (not _is_cont_reb_paper) and int(row.get("pyramid_level", 0) or 0) == 0 and float(row.get("addon_qty", 0.0) or 0.0) <= 0.0:
                if side == "LONG":
                    _cap_sl = entry * 0.985
                    _restored_sl = max(_restored_sl, _cap_sl) if _restored_sl > 0.0 else _cap_sl
                else:
                    _cap_sl = entry * 1.015
                    _restored_sl = min(_restored_sl, _cap_sl) if _restored_sl > 0.0 else _cap_sl
            bot.active_stop_loss = _restored_sl
            bot.active_take_profit = float(row.get("active_take_profit") or 0.0)
            bot.entry_fee_usdt = float(row.get("entry_fee_usdt") or 0.0)
            bot.partial_tp_taken = bool(row.get("partial_tp_taken", False))
            bot.pyramided = bool(row.get("pyramided", False))
            bot._bars_held = max(0, int(row.get("bars_held", 0) or 0))
            if row.get("entry_bar_ts") is not None:
                bot._entry_bar_ts = row.get("entry_bar_ts")
            if row.get("last_funding_slot") is not None:
                bot._last_funding_slot = row.get("last_funding_slot")
            bot._post_exit_cooldown = 0
            bot._locked_dir_until_reset = 0
        else:
            bot.position_side = "FLAT"
            bot.position = 0.0
            bot.entry_price = 0.0
            bot.active_stop_loss = 0.0
            bot.active_take_profit = 0.0
            bot.entry_fee_usdt = 0.0
            bot.partial_tp_taken = False
            bot.pyramided = False
            bot._bars_held = 0
            bot._post_exit_cooldown = max(0, int(row.get("post_exit_cooldown", 0) or 0))
            bot._locked_dir_until_reset = int(row.get("locked_dir_until_reset", 0) or 0)
        if "pyramid_level" in row:
            bot.pyramid_level = int(row.get("pyramid_level", 0) or 0)
        if "pyramid_last_trigger_px" in row:
            bot.pyramid_last_trigger_px = float(row.get("pyramid_last_trigger_px", 0.0) or 0.0)
        if "pyramid_initial_equity" in row:
            bot.pyramid_initial_equity = float(row.get("pyramid_initial_equity", 0.0) or 0.0)
        if "peak_favorable_px" in row:
            bot._peak_favorable_px = float(row.get("peak_favorable_px", 0.0) or 0.0)
        if "pyramid_managed_stop" in row:
            bot.pyramid_managed_stop = bool(row.get("pyramid_managed_stop", False))
        if side in ("LONG", "SHORT") and pos > 0.0 and entry > 0.0 and any(
            float(row.get(k, 0.0) or 0.0) > 0.0
            for k in ("base_qty", "addon_qty", "latched_addon_sl", "latched_base_sl", "pyramid_level")
        ):
            from crypto_trading.floating_profit_pyramider import PyramidState
            _base_q = float(row.get("base_qty", 0.0) or 0.0)
            _addon_q = float(row.get("addon_qty", 0.0) or 0.0)
            if _base_q <= 0.0 and _addon_q <= 0.0:
                _base_q = pos
            bot._pyramid_state = PyramidState(
                level=int(row.get("pyramid_level", 0) or 0),
                initial_equity=float(row.get("pyramid_initial_equity", 0.0) or bal or 10000.0),
                last_trigger_px=float(row.get("pyramid_last_trigger_px", 0.0) or entry),
                peak_favorable_px=float(row.get("peak_favorable_px", 0.0) or entry),
                base_qty=_base_q,
                addon_qty=_addon_q,
                latched_addon_sl=float(row.get("latched_addon_sl", 0.0) or 0.0),
                latched_base_sl=float(row.get("latched_base_sl", 0.0) or 0.0),
            )
            if bot._pyramid_state.latched_base_sl > 0.0:
                bot.pyramid_managed_stop = True
        elif side == "FLAT":
            bot._pyramid_state = None
            bot.pyramid_managed_stop = False
        restored_any = True

    if not restored_any:
        return None
    init_eq = float(hb.get("initial_equity_usdt") or 0.0)
    return init_eq if init_eq > 0.0 else None


_P416_RUNTIME_RATCHET_PERSIST = True


def restore_runtime_risk_state_from_heartbeat(
    manager: MultiSymbolBotManager,
    heartbeat_path: Path,
    trading_mode: str,
) -> int:
    if "LOCAL_PAPER" in str(trading_mode).upper() or not heartbeat_path.exists():
        return 0
    try:
        hb = json.loads(heartbeat_path.read_text(encoding="utf-8"))
    except Exception as _hb_exc:
        logging.getLogger("HeadlessCryptoBot").warning("Failed loading runtime heartbeat %s: %s", heartbeat_path, _hb_exc)
        return 0
    if not isinstance(hb, dict) or not isinstance(hb.get("symbols"), list):
        return 0
    bots = getattr(manager, "bots", {})
    restored_count = 0
    for row in hb["symbols"]:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or "")
        bot = bots.get(sym)
        if bot is None:
            continue
        side = str(row.get("position_side") or "FLAT").upper()
        pos = float(row.get("position") or 0.0)
        entry = float(row.get("entry_price") or 0.0)
        if side not in ("LONG", "SHORT") or pos <= 0.0 or entry <= 0.0:
            _cd_restored = max(0, int(row.get("post_exit_cooldown", 0) or 0))
            _lock_restored = int(row.get("locked_dir_until_reset", 0) or 0)
            bot._post_exit_cooldown = _cd_restored
            bot._locked_dir_until_reset = _lock_restored
            if _cd_restored > 0 or _lock_restored != 0:
                restored_count += 1
            continue
        _raw_pk = float(row.get("peak_favorable_px") or 0.0)
        if side == "LONG":
            _clean_pk = max(entry, _raw_pk) if _raw_pk > 0.0 else entry
        else:
            _clean_pk = min(entry, _raw_pk) if _raw_pk > 0.0 else entry
        bot._peak_favorable_px = _clean_pk
        _p425_hb_tag = "P425_LIVE_HEARTBEAT_SL_FLOOR"
        _ = _p425_hb_tag
        _restored_sl = float(row.get("active_stop_loss") or 0.0)
        _is_cont_reb = str(getattr(bot, "strategy_execution_mode", "") or row.get("strategy_execution_mode") or "").upper() == "CONTINUOUS_REBALANCE_MAKER"
        if (not _is_cont_reb) and int(row.get("pyramid_level", 0) or 0) == 0 and float(row.get("addon_qty", 0.0) or 0.0) <= 0.0:
            if side == "LONG":
                _cap_sl = entry * 0.985
                _restored_sl = max(_restored_sl, _cap_sl) if _restored_sl > 0.0 else _cap_sl
            else:
                _cap_sl = entry * 1.015
                _restored_sl = min(_restored_sl, _cap_sl) if _restored_sl > 0.0 else _cap_sl
        if _restored_sl > 0.0:
            bot.active_stop_loss = _restored_sl
        _restored_tp = float(row.get("active_take_profit") or 0.0)
        if _restored_tp > 0.0:
            bot.active_take_profit = _restored_tp
        bot.entry_fee_usdt = float(row.get("entry_fee_usdt") or 0.0)
        bot.partial_tp_taken = bool(row.get("partial_tp_taken", False))
        bot.pyramided = bool(row.get("pyramided", False))
        bot.pyramid_managed_stop = bool(row.get("pyramid_managed_stop", False))
        bot._bars_held = max(0, int(row.get("bars_held", 0) or 0))
        if row.get("entry_bar_ts") is not None:
            bot._entry_bar_ts = row.get("entry_bar_ts")
        if row.get("last_funding_slot") is not None:
            bot._last_funding_slot = row.get("last_funding_slot")
        bot.pyramid_level = int(row.get("pyramid_level", 0) or 0)
        bot.pyramid_last_trigger_px = float(row.get("pyramid_last_trigger_px", 0.0) or 0.0)
        bot.pyramid_initial_equity = float(row.get("pyramid_initial_equity", 0.0) or 0.0)
        if any(
            float(row.get(k, 0.0) or 0.0) > 0.0
            for k in ("base_qty", "addon_qty", "latched_addon_sl", "latched_base_sl", "pyramid_level")
        ):
            from crypto_trading.floating_profit_pyramider import PyramidState
            _base_q = float(row.get("base_qty", 0.0) or 0.0)
            _addon_q = float(row.get("addon_qty", 0.0) or 0.0)
            if _base_q <= 0.0 and _addon_q <= 0.0:
                _base_q = pos
            bot._pyramid_state = PyramidState(
                level=int(row.get("pyramid_level", 0) or 0),
                initial_equity=float(row.get("pyramid_initial_equity", 0.0) or row.get("balance_usdt", 0.0) or 5000.0),
                last_trigger_px=float(row.get("pyramid_last_trigger_px", 0.0) or entry),
                peak_favorable_px=_clean_pk,
                base_qty=_base_q,
                addon_qty=_addon_q,
                latched_addon_sl=float(row.get("latched_addon_sl", 0.0) or 0.0),
                latched_base_sl=float(row.get("latched_base_sl", 0.0) or 0.0),
            )
            if bot._pyramid_state.latched_base_sl > 0.0:
                bot.pyramid_managed_stop = True
        bot._restored_hb_side = side
        restored_count += 1
    return restored_count


def resolve_default_interval_sec(
    profile: str | None = None,
    env_interval: str | None = None,
) -> float:
    """Resolve polling interval: explicit env var wins; otherwise 15s when any 1m/3m/5m symbol runs, else 60s."""
    raw_env = env_interval if env_interval is not None else os.getenv("CRYPTO_BOT_INTERVAL_SEC", "")
    if str(raw_env).strip():
        return max(1.0, float(raw_env))
    tfs_raw = (os.getenv("CRYPTO_SYMBOL_TIMEFRAMES", "") + "," + os.getenv("CRYPTO_SYMBOL_PROFILES", "")).lower()
    if any(tok in tfs_raw for tok in (":1m", ":3m", ":5m")):
        return 15.0
    prof = (profile if profile is not None else (os.getenv("CRYPTO_STRATEGY_PROFILE") or "cta_trend_4h")).strip().lower()
    return 60.0 if "4h" in prof else 15.0


def _should_consume_crypto_restart_flag(proc_start_ts: float, flag_paths: list[Path]) -> bool:
    _p419_marker = "P419_CRYPTO_GRACEFUL_RESTART"
    _ = _p419_marker
    triggered = False
    for fp in flag_paths:
        try:
            if not fp.exists():
                continue
            req_ts = float(fp.stat().st_mtime)
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("requested_at_epoch") is not None:
                    req_ts = max(req_ts, float(raw["requested_at_epoch"]))
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at headless_crypto_bot.py:536: %s", type(_silent_exc).__name__, _silent_exc)
            if req_ts > proc_start_ts:
                triggered = True
                fp.unlink(missing_ok=True)
            else:
                fp.unlink(missing_ok=True)
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at headless_crypto_bot.py:541: %s", type(_silent_exc).__name__, _silent_exc)
    return triggered


def bootstrap_approved_profile_env(
    base_dir: Path | None = None,
    *,
    force: bool = False,
) -> dict[str, str]:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    applied: dict[str, str] = {}
    chosen_profile = "vol_target_tsmom_4h"
    chosen_symbols = "BTC/USDT,ETH/USDT,BNB/USDT,LINK/USDT,SUI/USDT"
    chosen_tfs = "BTC/USDT:4h,ETH/USDT:4h,BNB/USDT:4h,LINK/USDT:4h,SUI/USDT:4h"
    chosen_sym_profiles = ""
    chosen_sec_profiles = ""
    is_live_approved = False
    ap_path = root / "data_persistence" / "approved_crypto_profiles.json"
    if ap_path.is_file():
        try:
            ap_obj = json.loads(ap_path.read_text(encoding="utf-8-sig"))
            if isinstance(ap_obj, dict):
                is_live_approved = ap_obj.get("live_order_entry_approved") is True
                eligible = [
                    r
                    for r in (ap_obj.get("profiles") or [])
                    if isinstance(r, dict) and str(r.get("verdict") or "").upper() in ("PROMOTE", "PAPER_ONLY")
                ]
                if eligible:
                    ranked = sorted(
                        eligible,
                        key=lambda r: (
                            1 if str(r.get("verdict") or "").upper() == "PROMOTE" else 0,
                            float(r.get("full_net_return_pct") or 0.0),
                            float(r.get("crypto_fitness") or 0.0),
                        ),
                        reverse=True,
                    )
                    chosen_profile = str(ranked[0].get("strategy_name") or chosen_profile).strip().lower()
                    sym_list: list[str] = []
                    tf_list: list[str] = []
                    prof_list: list[str] = []
                    sec_list: list[str] = []
                    for row in ranked:
                        s_raw = str(row.get("symbol") or "").upper().strip()
                        if s_raw and "/" not in s_raw and s_raw.endswith("USDT") and len(s_raw) > 4:
                            s_norm = f"{s_raw[:-4]}/USDT"
                        else:
                            s_norm = s_raw
                        tf_norm = str(row.get("timeframe") or "").lower().strip()
                        p_name = str(row.get("strategy_name") or "").lower().strip()
                        if s_norm and tf_norm and p_name:
                            if s_norm not in sym_list:
                                sym_list.append(s_norm)
                                tf_list.append(f"{s_norm}:{tf_norm}")
                                prof_list.append(f"{s_norm}:{p_name}:{tf_norm}")
                            else:
                                sec_entry = f"{p_name}:{s_norm}:{tf_norm}"
                                if sec_entry not in sec_list:
                                    sec_list.append(sec_entry)
                    if sym_list:
                        chosen_symbols = ",".join(sym_list)
                        chosen_tfs = ",".join(tf_list)
                        chosen_sym_profiles = ",".join(prof_list)
                    chosen_sec_profiles = ",".join(sec_list)
        except Exception as _bp_exc:
            _logger.debug("bootstrap_approved_profile_env read skipped: %s", _bp_exc)

    env_defaults = {
        "CRYPTO_STRATEGY_PROFILE": chosen_profile,
        "CRYPTO_BOT_SYMBOLS": chosen_symbols,
        "CRYPTO_SYMBOL_TIMEFRAMES": chosen_tfs,
        "CRYPTO_SYMBOL_PROFILES": chosen_sym_profiles,
        "CRYPTO_MULTI_FAMILY_ENABLED": "true",
        "CRYPTO_SECONDARY_PROFILES": chosen_sec_profiles,
    }
    if not is_live_approved:
        env_defaults.update(
            {
                "CRYPTO_TREND_SLEEVE_TESTNET_ENABLED": "true",
                "CRYPTO_TREND_SLEEVE_BUDGET_RATIO": "0.75",
                "CRYPTO_VT_VOL_ESTIMATOR": "yz",
                "CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED": "true",
                "CRYPTO_MULTI_SLEEVE_NETTING_ENABLED": "true",
                "CRYPTO_SLEEVE_C_FULL_UNIVERSE": "true",
            }
        )
    for k, v in env_defaults.items():
        if force or (not os.environ.get(k, "").strip()):
            os.environ[k] = v
            applied[k] = v
    return applied


def run_headless_crypto(
    *,
    symbols: list[str] | None = None,
    interval_sec: float | None = None,
    iterations: int | None = None,
    status_path: str | Path | None = None,
    manager: MultiSymbolBotManager | None = None,
    log_path: str | Path | None = None,
    lock_path: str | Path | None = None,
) -> dict[str, Any]:
    if not os.getenv("PYTEST_CURRENT_TEST"):
        bootstrap_approved_profile_env(BASE_DIR)
    os.environ.setdefault("CRYPTO_STRATEGY_PROFILE", "cta_trend_4h")
    effective_interval = (
        max(1.0, float(interval_sec))
        if interval_sec is not None
        else resolve_default_interval_sec(os.getenv("CRYPTO_STRATEGY_PROFILE"))
    )
    exec_tf = os.getenv("CRYPTO_EXEC_TIMEFRAME", "").strip() or None
    bot_logger = configure_crypto_bot_logger(log_path=log_path)
    settings = get_settings()
    mode_str = str(getattr(settings, "trading_mode", "PAPER"))
    syms = symbols or parse_configured_symbols()
    _data_dir_env = os.getenv("DATA_DIR", "").strip()
    _data_dir = Path(_data_dir_env) if _data_dir_env else (BASE_DIR / "data_persistence")
    out_path = Path(status_path) if status_path else (_data_dir / "crypto_bot_heartbeat.json")
    _lock_fh = None
    if lock_path is not None or (manager is None and not os.getenv("PYTEST_CURRENT_TEST")):
        _local_state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "") or out_path.parent)
        _default_lock = (_local_state_dir / "crypto_bot_heartbeat.lock") if os.getenv("QUANT_LOCAL_STATE_DIR") else out_path.with_suffix(".lock")
        _lock_fh = acquire_single_instance_lock(lock_path or _default_lock)
    try:
        return _run_headless_crypto_loop(
            syms=syms,
            effective_interval=effective_interval,
            iterations=iterations,
            out_path=out_path,
            manager=manager,
            bot_logger=bot_logger,
            mode_str=mode_str,
            exec_tf=exec_tf,
            settings=settings,
        )
    finally:
        release_single_instance_lock(_lock_fh)


def _build_headless_exchange_context(
    settings: Any,
    bot_logger: logging.Logger,
) -> tuple[Any | None, Any | None]:
    """Instantiate real exchange adapter + ReconciliationService for BINANCE_TESTNET / BITUNIX_LIVE."""
    mode = getattr(settings, "trading_mode", TradingMode.LOCAL_PAPER)
    if mode == TradingMode.BINANCE_TESTNET:
        from crypto_trading.reconciliation_service import ReconciliationService
        from crypto_trading.settings import DEFAULT_SETTLEMENT_CURRENCY
        from crypto_trading.testnet_client import BinanceTestnetClient

        adapter = BinanceTestnetClient(
            api_key=getattr(settings, "binance_api_key", "") or None,
            api_secret=getattr(settings, "binance_api_secret", "") or None,
            market_type="future",
            settlement=DEFAULT_SETTLEMENT_CURRENCY,
        )
        recon = ReconciliationService()
        if getattr(adapter, "mock_mode", True) or not getattr(adapter, "is_connected", False):
            _emit_log(
                bot_logger,
                "warning",
                "[CRYPTO_TESTNET_UNCONFIGURED] BINANCE_TESTNET active without valid API keys; staying fail-closed (reconciliation disabled).",
            )
        return adapter, recon
    if mode == TradingMode.BITUNIX_LIVE:
        from crypto_trading.bitunix_client import BitunixClient
        from crypto_trading.reconciliation_service import ReconciliationService

        adapter = BitunixClient(
            api_key=getattr(settings, "bitunix_api_key", "") or None,
            api_secret=getattr(settings, "bitunix_api_secret", "") or None,
            settings=settings,
        )
        recon = ReconciliationService()
        return adapter, recon
    return None, None


def _sync_headless_reconciliation(
    mgr: MultiSymbolBotManager,
    adapter: Any,
    recon_svc: Any,
    mode_str: str,
    bot_logger: logging.Logger,
) -> bool:
    """Reconcile headless MultiSymbolBotManager state with remote Testnet/Bitunix exchange."""
    if adapter is None or recon_svc is None:
        return True
    mode_u = str(mode_str or "").upper()
    if "BINANCE_TESTNET" in mode_u and (
        getattr(adapter, "mock_mode", True) or not getattr(adapter, "is_connected", False)
    ):
        recon_svc.is_reconciled = False
        return False
    try:
        from crypto_trading.reconciliation_service import _normalize_recon_symbol

        bal = adapter.fetch_balance() if hasattr(adapter, "fetch_balance") else {}
        rem_pos = (adapter.fetch_positions() if hasattr(adapter, "fetch_positions") else []) or []
        bots_list = list(getattr(mgr, "bots", {}).values())
        rem_orders: list[dict[str, Any]] = []
        _oo_ok_syms: set[str] = set()
        oo_fn = getattr(adapter, "fetch_open_orders", None)
        if callable(oo_fn):
            _oo_syms = [
                bsym for bsym in dict.fromkeys(getattr(b, "symbol", "") for b in bots_list)
                if bsym
            ]
            if _oo_syms:
                from concurrent.futures import ThreadPoolExecutor as _OOExec
                def _fetch_oo_sym(_bs: str) -> tuple[str, list[Any] | None]:
                    try:
                        return (_bs, list(oo_fn(_bs) or []))
                    except Exception as _oo_exc:
                        _emit_log(bot_logger, "warning", f"[CRYPTO_RECON_WARN] fetch_open_orders failed for {_bs}: {_oo_exc}")
                        return (_bs, None)
                with _OOExec(max_workers=min(5, len(_oo_syms))) as _ooe:
                    for _bs_k, _oo_rows in _ooe.map(_fetch_oo_sym, _oo_syms):
                        if _oo_rows is not None:
                            rem_orders.extend(_oo_rows)
                            _oo_ok_syms.add(_bs_k)
        raw_eq = (bal or {}).get("total_equity")
        if raw_eq is None:
            _emit_log(bot_logger, "warning", f"[CRYPTO_RECON_WARN] Unavailable remote total_equity: {(bal or {}).get('error')}")
            return bool(getattr(recon_svc, "is_reconciled", False))
        rem_eq = float(raw_eq)
        setattr(recon_svc, "_last_remote_equity", rem_eq)
        _raw_wallet = (bal or {}).get("wallet_balance")
        _raw_upnl = (bal or {}).get("unrealized_pnl")
        _pos_upnl_sum = sum(
            float(rp.get("unrealized_pnl") or rp.get("unrealizedPnl") or 0.0)
            for rp in rem_pos
            if isinstance(rp, dict)
        )
        if _raw_wallet is not None and float(_raw_wallet) > 0.0:
            rem_wallet = float(_raw_wallet)
        elif _raw_upnl is not None:
            rem_wallet = max(0.0, rem_eq - float(_raw_upnl))
        elif _pos_upnl_sum != 0.0:
            rem_wallet = max(0.0, rem_eq - _pos_upnl_sum)
        else:
            rem_wallet = rem_eq
        remote_map: dict[str, float] = {}
        remote_entry_map: dict[str, float] = {}
        for rp in rem_pos:
            nsym = _normalize_recon_symbol(str(rp.get("symbol", "")))
            amt = abs(float(rp.get("contracts") or rp.get("amount") or 0.0))
            side = str(rp.get("side", "LONG")).upper()
            if nsym and amt > 0.0:
                remote_map[nsym] = amt if side in ("LONG", "BUY") else -amt
                ep = float(rp.get("entry_price") or rp.get("entryPrice") or 0.0)
                if ep > 0.0:
                    remote_entry_map[nsym] = ep
        if hasattr(mgr, "seed_external_positions_from_remote"):
            try:
                mgr.seed_external_positions_from_remote(rem_pos)
            except Exception as _sep_exc:
                _emit_log(bot_logger, "debug", f"[CRYPTO_RECON_DEBUG] seed_external_positions_from_remote skipped: {_sep_exc}")
        loc_pos: dict[str, float] = {}
        for b in bots_list:
            b.balance_usdt = rem_wallet
            rm = getattr(b, "risk_manager", None)
            if rm is not None and rem_eq > 0.0 and not getattr(b, "_risk_capital_anchored", False):
                rm.initial_capital = rem_eq
                rm.peak_capital = rem_eq
                rm.current_capital = rem_eq
                if not bool(getattr(rm, "kill_switch_triggered", False)):
                    rm.is_halted = False
                b._risk_capital_anchored = True
            bsym = _normalize_recon_symbol(getattr(b, "symbol", "BTC/USDT"))
            target_pos = remote_map.get(bsym, 0.0)
            b.position = abs(target_pos)
            b.position_side = "LONG" if target_pos > 0.0 else ("SHORT" if target_pos < 0.0 else "FLAT")
            if b.position_side == "FLAT":
                b.entry_price = 0.0
                b.active_stop_loss = 0.0
                b.active_take_profit = 0.0
                b.partial_tp_taken = False
                b.pyramided = False
                b.pyramid_managed_stop = False
                if hasattr(b, "_bars_held"):
                    b._bars_held = 0
                if hasattr(b, "_peak_favorable_px"):
                    b._peak_favorable_px = 0.0
                if hasattr(b, "_pyramid_state"):
                    b._pyramid_state = None
                if hasattr(b, "_restored_hb_side"):
                    b._restored_hb_side = None
                if hasattr(b, "entry_fee_usdt"):
                    b.entry_fee_usdt = 0.0
                if hasattr(b, "_entry_fee_usdt"):
                    b._entry_fee_usdt = 0.0
                if hasattr(b, "_entry_bar_ts"):
                    b._entry_bar_ts = None
            else:
                if bsym in remote_entry_map:
                    b.entry_price = remote_entry_map[bsym]
                _hb_side = getattr(b, "_restored_hb_side", None)
                if _hb_side is not None:
                    if _hb_side != b.position_side:
                        b.active_stop_loss = 0.0
                        b.active_take_profit = 0.0
                        b.partial_tp_taken = False
                        b.pyramided = False
                        b.pyramid_managed_stop = False
                        if hasattr(b, "_peak_favorable_px"):
                            b._peak_favorable_px = 0.0
                        if hasattr(b, "_pyramid_state"):
                            b._pyramid_state = None
                        if hasattr(b, "_bars_held"):
                            b._bars_held = 0
                    b._restored_hb_side = None
                _p425_sync_tag = "P425_EXCHANGE_SYNC_SL_FLOOR"
                _ = _p425_sync_tag
                _cur_sync_sl = float(getattr(b, "active_stop_loss", 0.0) or 0.0)
                _b_cont_reb = str(getattr(b, "strategy_execution_mode", "") or "").upper() == "CONTINUOUS_REBALANCE_MAKER"
                if (not _b_cont_reb) and _cur_sync_sl <= 0.0 and float(getattr(b, "entry_price", 0.0) or 0.0) > 0.0:
                    b.active_stop_loss = float(b.entry_price) * (0.985 if b.position_side == "LONG" else 1.015)
            if abs(target_pos) > 0.0:
                if hasattr(b, "_entry_bar_ts") and getattr(b, "_entry_bar_ts", None) is None:
                    b._entry_bar_ts = getattr(b, "_last_bar_ts", None) or datetime.now(timezone.utc).isoformat()
                if hasattr(b, "_last_funding_slot") and getattr(b, "_last_funding_slot", None) is None:
                    b._last_funding_slot = int(datetime.now(timezone.utc).timestamp() // (8 * 3600))
                if hasattr(b, "base_qty"):
                    b.base_qty = min(float(getattr(b, "base_qty", 0.0) or 0.0), abs(target_pos))
                if hasattr(b, "addon_qty"):
                    b.addon_qty = max(0.0, abs(target_pos) - float(getattr(b, "base_qty", 0.0) or 0.0))
                loc_pos[bsym] = target_pos
        bot_syms = {_normalize_recon_symbol(getattr(b, "symbol", "")) for b in bots_list}
        for rsym, ramt in remote_map.items():
            if rsym not in loc_pos and abs(ramt) > 1e-4:
                loc_pos[rsym] = ramt
        ext_pos_map: dict[str, float] = {}
        for rsym, ramt in remote_map.items():
            if rsym not in bot_syms and abs(float(ramt or 0.0)) > 1e-8:
                _ep = abs(float(ramt) * float(remote_entry_map.get(rsym, 0.0) or 0.0))
                if _ep > 0.0:
                    ext_pos_map[rsym] = float(_ep) if float(ramt) > 0 else -float(_ep)
        try:
            mgr.external_positions_notional = ext_pos_map
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at headless_crypto_bot.py:764: %s", type(_silent_exc).__name__, _silent_exc)
        recon_svc.reconcile(
            local_positions=loc_pos,
            remote_positions=rem_pos,
            local_orders=[],
            remote_orders=rem_orders,
            local_balance=rem_eq,
            remote_balance=rem_eq,
        )
        if _oo_ok_syms:
            _fetch_order_fn = getattr(adapter, "fetch_order", None)
            _reconciled_oms: set[int] = set()
            for b in bots_list:
                bsym = getattr(b, "symbol", "")
                bom = getattr(b, "order_manager", None)
                if not bsym or bsym not in _oo_ok_syms or bom is None or not hasattr(bom, "reconcile_open_orders"):
                    continue
                if (id(bom), bsym) in _reconciled_oms:
                    continue
                _reconciled_oms.add((id(bom), bsym))
                try:
                    _rec_res = bom.reconcile_open_orders(
                        rem_orders,
                        symbol=bsym,
                        fetch_order_fn=_fetch_order_fn if callable(_fetch_order_fn) else None,
                        stale_ack_seconds=300.0,
                    )
                    if sum(_rec_res.get(k, 0) for k in ("resolved_filled", "resolved_cancelled", "resolved_rejected")) > 0:
                        _emit_log(bot_logger, "info", f"[ORDER_LOCK_RECONCILED] {bsym}: {_rec_res}")
                except Exception as _om_exc:
                    _emit_log(bot_logger, "debug", f"[ORDER_LOCK_RECON_SKIP] {bsym}: {_om_exc}")
        return bool(recon_svc.is_ready_for_trading())
    except Exception as _recon_exc:
        _emit_log(bot_logger, "warning", f"[CRYPTO_RECON_ERROR] {_recon_exc}")
        return False


def _enforce_exchange_leverage(
    adapter: Any,
    symbols: list[str] | set[str] | tuple[str, ...],
    bot_logger: logging.Logger,
    *,
    settings: Any | None = None,
    target_leverage: int | None = None,
) -> dict[str, Any]:
    if adapter is None or not callable(getattr(adapter, "set_leverage", None)):
        return {"applied": [], "failed": []}
    if getattr(adapter, "mock_mode", False) or not getattr(adapter, "is_connected", True):
        return {"applied": [], "failed": []}
    raw_env = os.getenv("CRYPTO_EXCHANGE_LEVERAGE", "3").strip() or "3"
    try:
        lev = int(target_leverage if target_leverage is not None else float(raw_env))
    except (TypeError, ValueError):
        lev = 3
    lev = max(1, min(5, lev))
    if settings is not None:
        try:
            s_max = float(getattr(settings, "max_leverage", 0.0) or 0.0)
            if math.isfinite(s_max) and s_max >= 1.0:
                lev = min(lev, max(1, int(s_max)))
        except (TypeError, ValueError) as _silent_exc:
            _logger.debug("Suppressed %s at headless_crypto_bot.py:825: %s", type(_silent_exc).__name__, _silent_exc)
    applied: list[str] = []
    failed: list[str] = []
    seen: set[str] = set()
    for sym in symbols:
        s = str(sym or "").strip().upper().split(":")[0]
        if not s or s in seen:
            continue
        seen.add(s)
        try:
            res = adapter.set_leverage(s, lev)
            if isinstance(res, dict) and res.get("success") is False:
                failed.append(f"{s}:{res.get('error') or res.get('message') or 'ERR'}")
            else:
                applied.append(s)
        except Exception as exc:
            failed.append(f"{s}:{exc}")
    if applied or failed:
        _emit_log(
            bot_logger,
            "info" if not failed else "warning",
            f"[CRYPTO_LEVERAGE_SYNC] target={lev}x applied={len(applied)} failed={len(failed)} {failed[:4] if failed else ''}".strip(),
        )
    return {"target_leverage": lev, "applied": applied, "failed": failed}


def _reap_unmanaged_orphan_positions(
    adapter: Any,
    managed_symbols: set[str],
    mode_str: str,
    bot_logger: logging.Logger,
    *,
    order_manager: Any | None = None,
    sync_service: Any | None = None,
) -> list[dict[str, Any]]:
    if adapter is None or "LOCAL_PAPER" in str(mode_str or "").upper():
        return []
    if getattr(adapter, "mock_mode", True) or not getattr(adapter, "is_connected", False):
        return []
    from crypto_trading.reconciliation_service import _normalize_recon_symbol
    allowed = {_normalize_recon_symbol(s) for s in (managed_symbols or set()) if s}
    try:
        approved_profs = load_approved_crypto_profiles() or []
        approved_syms = {
            _normalize_recon_symbol(str(p.get("symbol") or ""))
            for p in approved_profs
            if isinstance(p, dict) and p.get("symbol")
        }
        if not approved_syms:
            _emit_log(
                bot_logger,
                "error",
                "[CRYPTO_ORPHAN_FAIL_CLOSED] approved_profiles is empty/invalid -> aborting auto-close",
            )
            return [{"action": "FAIL_CLOSED_ABORT", "reason": "EMPTY_APPROVED_PROFILES", "managed": sorted(allowed)}]
        if not (allowed & approved_syms):
            _emit_log(
                bot_logger,
                "error",
                f"[CRYPTO_ORPHAN_FAIL_CLOSED] managed_symbols={sorted(allowed)} has 0 overlap with approved_profiles={sorted(approved_syms)} -> aborting auto-close",
            )
            return [{"action": "FAIL_CLOSED_ABORT", "managed": sorted(allowed), "approved": sorted(approved_syms)}]
    except Exception as _prof_exc:
        _emit_log(bot_logger, "error", f"[CRYPTO_ORPHAN_FAIL_CLOSED] profile check error -> aborting auto-close: {_prof_exc}")
        return [{"action": "FAIL_CLOSED_ABORT", "reason": f"PROFILE_CHECK_ERROR:{type(_prof_exc).__name__}", "managed": sorted(allowed)}]
    mode_u = str(mode_str or "").upper()
    env_flag = os.getenv("CRYPTO_AUTO_CLOSE_ORPHAN_POSITIONS", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        auto_close = True
    elif env_flag in ("0", "false", "no", "off"):
        auto_close = False
    else:
        auto_close = "TESTNET" in mode_u
    try:
        positions = adapter.fetch_positions() or []
    except Exception as exc:
        _emit_log(bot_logger, "warning", f"[CRYPTO_ORPHAN_SCAN_WARN] {exc}")
        return []
    actions: list[dict[str, Any]] = []
    for rp in positions:
        if not isinstance(rp, dict):
            continue
        ns = _normalize_recon_symbol(str(rp.get("symbol") or ""))
        if not ns or ns in allowed:
            continue
        raw_amt = rp.get("contracts")
        if raw_amt is None:
            raw_amt = rp.get("amount")
        if raw_amt is None:
            raw_amt = rp.get("positionAmt")
        try:
            amt_signed = float(raw_amt or 0.0)
            qty = abs(amt_signed)
            entry_px = float(rp.get("entryPrice") or rp.get("entry_price") or 0.0)
            mark_px = float(rp.get("markPrice") or rp.get("mark_price") or entry_px or 0.0)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(qty) and qty > 0.0):
            continue
        raw_sd = str(rp.get("side") or "").strip().upper()
        is_short = (raw_sd in ("SHORT", "SELL")) or (raw_sd not in ("LONG", "BUY") and amt_signed < 0.0)
        pos_side = "SHORT" if is_short else "LONG"
        close_side = "BUY" if is_short else "SELL"
        notional = qty * mark_px if (math.isfinite(mark_px) and mark_px > 0.0) else 0.0
        if not auto_close:
            _emit_log(
                bot_logger,
                "warning",
                f"[CRYPTO_ORPHAN_ALERT] unmanaged position {ns} {pos_side} qty={qty} notional={notional:.2f} USDT (auto_close=False)",
            )
            actions.append({"symbol": ns, "action": "ALERT_ONLY", "qty": qty, "notional": round(notional, 2)})
            continue
        try:
            if hasattr(adapter, "fetch_open_orders") and hasattr(adapter, "cancel_order"):
                try:
                    oo_list = adapter.fetch_open_orders(ns) or []
                    for oo in oo_list:
                        oid = str((oo or {}).get("id") or (oo or {}).get("orderId") or "").strip()
                        if oid:
                            try:
                                adapter.cancel_order(oid, ns)
                            except Exception as _cn_exc:
                                _emit_log(bot_logger, "debug", f"[CRYPTO_ORPHAN_CANCEL_SKIP] {ns} oid={oid}: {_cn_exc}")
                except Exception as _oo_exc:
                    _emit_log(bot_logger, "debug", f"[CRYPTO_ORPHAN_OO_SCAN_SKIP] {ns}: {_oo_exc}")
            norm_qty = qty
            if hasattr(adapter, "amount_to_precision"):
                try:
                    norm_qty = float(adapter.amount_to_precision(ns, qty))
                except Exception as _nq_exc:
                    _emit_log(bot_logger, "debug", f"[CRYPTO_ORPHAN_PREC_SKIP] {ns}: {_nq_exc}")
                    norm_qty = qty
            client_tag = f"orphan_sweep_{ns}_{pos_side}_{norm_qty:.8f}_{int(round(entry_px * 1e4))}"
            if order_manager is not None and hasattr(order_manager, "execute_with_idempotency"):
                res = order_manager.execute_with_idempotency(
                    client=adapter,
                    symbol=ns,
                    side=close_side,
                    order_type="market",
                    amount=norm_qty,
                    price=mark_px if mark_px > 0.0 else None,
                    reduce_only=True,
                    post_only=False,
                    time_in_force="IOC",
                    client_tag=client_tag,
                )
            else:
                res = adapter.place_order(
                    symbol=ns,
                    side=close_side,
                    order_type="market",
                    amount=norm_qty,
                    reduce_only=True,
                )
            ok = not (isinstance(res, dict) and res.get("success") is False)
            ex_oid = ""
            fill_qty = norm_qty
            fill_px = mark_px
            fill_status = "FILLED"
            if isinstance(res, dict):
                ex_oid = str(res.get("id") or res.get("orderId") or res.get("exchange_order_id") or "").strip()
                if res.get("filled") is not None:
                    try:
                        _fv = float(res.get("filled") or 0.0)
                        if _fv > 0.0:
                            fill_qty = _fv
                    except (TypeError, ValueError) as _exc_l1054:
                        _logger.debug("Suppressed %s at headless_crypto_bot.py:1054: %s", type(_exc_l1054).__name__, _exc_l1054)
                if res.get("average") or res.get("price"):
                    try:
                        _fp = float(res.get("average") or res.get("price") or 0.0)
                        if _fp > 0.0:
                            fill_px = _fp
                    except (TypeError, ValueError) as _exc_l1061:
                        _logger.debug("Suppressed %s at headless_crypto_bot.py:1061: %s", type(_exc_l1061).__name__, _exc_l1061)
                if str(res.get("status") or "").strip().lower() in ("partially_filled", "partial"):
                    fill_status = "PARTIALLY_FILLED"
            if ex_oid and hasattr(adapter, "fetch_order"):
                try:
                    auth_ord = adapter.fetch_order(ex_oid, ns) or {}
                    if isinstance(auth_ord, dict):
                        _afq = float(auth_ord.get("filled") or 0.0)
                        _afp = float(auth_ord.get("average") or auth_ord.get("price") or 0.0)
                        if _afq > 0.0:
                            fill_qty = _afq
                        if _afp > 0.0:
                            fill_px = _afp
                        _ast = str(auth_ord.get("status") or "").strip().lower()
                        if _ast in ("closed", "filled"):
                            fill_status = "FILLED"
                        elif _ast in ("partially_filled", "partial"):
                            fill_status = "PARTIALLY_FILLED"
                        elif _ast in ("canceled", "cancelled", "expired", "rejected") and _afq <= 0.0:
                            fill_status = _ast.upper()
                            fill_qty = 0.0
                            ok = False
                except Exception as _fo_exc:
                    _emit_log(bot_logger, "debug", f"[CRYPTO_ORPHAN_FETCH_ORD_SKIP] {ns} oid={ex_oid}: {_fo_exc}")
            if ok and fill_qty > 0.0 and sync_service is not None and ex_oid:
                try:
                    _book_db = getattr(sync_service, "db_path", None) or getattr(sync_service, "_db_path", None)
                    if _book_db:
                        _book_orphan_fill_idempotent(
                            Path(str(_book_db)),
                            symbol=ns,
                            side=close_side,
                            pos_side=pos_side,
                            exchange_order_id=ex_oid,
                            fill_qty=fill_qty,
                            fill_px=fill_px,
                            entry_px=entry_px,
                            status=fill_status,
                            reason=f"ORPHAN_SWEEP:{client_tag}",
                        )
                except Exception as _bk_exc:
                    _emit_log(bot_logger, "warning", f"[CRYPTO_ORPHAN_BOOK_WARN] {ns} oid={ex_oid}: {_bk_exc}")
            _emit_log(
                bot_logger,
                "warning" if ok else "error",
                f"[CRYPTO_ORPHAN_REAPED] {ns} {close_side} qty={fill_qty} status={fill_status} oid={ex_oid} notional={notional:.2f} USDT ok={ok}",
            )
            actions.append({"symbol": ns, "action": "CLOSED" if ok else "CLOSE_FAILED", "qty": fill_qty, "status": fill_status, "exchange_order_id": ex_oid, "notional": round(notional, 2), "ok": ok})
        except Exception as exc:
            _emit_log(bot_logger, "error", f"[CRYPTO_ORPHAN_REAP_ERR] {ns}: {exc}")
            actions.append({"symbol": ns, "action": "CLOSE_ERROR", "qty": qty, "error": str(exc)})
    return actions


def _book_orphan_fill_idempotent(
    db_path: Path,
    *,
    symbol: str,
    side: str,
    pos_side: str,
    exchange_order_id: str,
    fill_qty: float,
    fill_px: float,
    entry_px: float,
    status: str,
    reason: str,
    fill_ts: str | None = None,
) -> bool:
    import sqlite3
    if not db_path.exists() or not exchange_order_id or fill_qty <= 0.0 or fill_px <= 0.0:
        return False
    now_iso = str(fill_ts) if fill_ts else datetime.now(timezone.utc).isoformat()
    cost = float(fill_qty) * float(fill_px)
    fee = cost * 0.0005
    raw_pnl = ((fill_px - entry_px) * fill_qty if pos_side == "LONG" else (entry_px - fill_px) * fill_qty) if entry_px > 0.0 else 0.0
    net_pnl = raw_pnl - fee
    pnl_pct = (net_pnl / (entry_px * fill_qty)) * 100.0 if (entry_px > 0.0 and fill_qty > 0.0) else 0.0
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        conn.execute("BEGIN IMMEDIATE")
        wrote_any = False
        o_row = conn.execute("SELECT timestamp FROM orders WHERE exchange_order_id = ? LIMIT 1", (str(exchange_order_id),)).fetchone()
        if o_row is None:
            conn.execute(
                "INSERT INTO orders (symbol, side, order_type, price, amount, cost, fee, status, exchange_order_id, reason, timestamp) "
                "VALUES (?, ?, 'MARKET', ?, ?, ?, ?, ?, ?, ?, ?)",
                (symbol, side, fill_px, fill_qty, cost, fee, status, str(exchange_order_id), reason, now_iso),
            )
            wrote_any = True
            eff_ts = now_iso
        else:
            eff_ts = str(o_row[0] or now_iso)
        t_exists = conn.execute("SELECT 1 FROM trade_logs WHERE exchange_order_id = ? LIMIT 1", (str(exchange_order_id),)).fetchone()
        if t_exists is None:
            conn.execute(
                "INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, exchange_order_id, timestamp) "
                "VALUES (?, 'CLOSE', ?, ?, ?, ?, ?, ?, ?, ?)",
                (symbol, side, fill_px, fill_qty, net_pnl, pnl_pct, reason, str(exchange_order_id), eff_ts),
            )
            wrote_any = True
        if status == "FILLED":
            conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
        conn.commit()
        return wrote_any
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def _run_headless_crypto_loop(
    *,
    syms: list[str],
    effective_interval: float,
    iterations: int | None,
    out_path: Path,
    manager: MultiSymbolBotManager | None,
    bot_logger: logging.Logger,
    mode_str: str,
    exec_tf: str | None,
    settings: Any | None = None,
) -> dict[str, Any]:
    _secondary_profiles: list[dict[str, Any]] = []
    try:
        from crypto_trading.multi_symbol_runner import parse_secondary_family_profiles_from_env
        _secondary_profiles = parse_secondary_family_profiles_from_env()
    except Exception as _prof_exc:
        _emit_log(bot_logger, "warning", f"[CRYPTO_SECONDARY_PROFILES_WARN] {_prof_exc}")
        _secondary_profiles = []
    _adapter: Any | None = None
    _recon_svc: Any | None = None
    if manager is not None:
        mgr = manager
    else:
        _eff_settings = settings or get_settings()
        _adapter, _recon_svc = _build_headless_exchange_context(_eff_settings, bot_logger)
        _mgr_kwargs: dict[str, Any] = {"symbols": syms, "exec_timeframe": exec_tf, "secondary_profiles": _secondary_profiles}
        if _adapter is not None:
            _mgr_kwargs["exchange_adapter"] = _adapter
            _mgr_kwargs["reconciliation_service"] = _recon_svc
        try:
            mgr = MultiSymbolBotManager(**_mgr_kwargs)
        except TypeError:
            _mgr_kwargs.pop("secondary_profiles", None)
            mgr = MultiSymbolBotManager(**_mgr_kwargs)
    def _write_hb_local_first(hb_payload: dict[str, Any], tag: str = "") -> None:
        _local_hb_dir: Path | None = None
        if out_path.name == "crypto_bot_heartbeat.json" and not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                from data_persistence.state_paths import resolve_local_state_dir
                _local_hb_dir = resolve_local_state_dir()
            except Exception as _sd_exc:
                _emit_log(bot_logger, "debug", f"[CRYPTO_LOCAL_STATE_DIR_WARN] {tag} error={_sd_exc}")
                _env_sd = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
                if _env_sd:
                    _local_hb_dir = Path(_env_sd)
        elif os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() and out_path.name == "crypto_bot_heartbeat.json":
            _local_hb_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "").strip())
        if _local_hb_dir is not None:
            _local_hb = _local_hb_dir / "crypto_bot_heartbeat.json"
            try:
                _atomic_write_json(_local_hb, hb_payload)
            except Exception as _loc_exc:
                _emit_log(bot_logger, "warning", f"[CRYPTO_LOCAL_HEARTBEAT_WRITE_WARN] {tag} error={_loc_exc}")
        try:
            if _local_hb_dir is None or (_local_hb_dir / "crypto_bot_heartbeat.json").resolve() != out_path.resolve():
                _atomic_write_json(out_path, hb_payload)
        except Exception as _drv_exc:
            _emit_log(bot_logger, "warning", f"[CRYPTO_HEARTBEAT_WRITE_WARN] {tag} error={_drv_exc}")

    from crypto_trading.execution_core import build_startup_heartbeat as _ec_build_startup_hb
    _starting_snap = _ec_build_startup_hb(
        pid=os.getpid(),
        trading_mode=mode_str,
        symbols=list(syms),
        status="STARTING",
    )
    _starting_snap["mode"] = mode_str
    _starting_snap["symbols"] = list(syms)
    _starting_snap["updated_at"] = _starting_snap["updated_at_utc"]
    _write_hb_local_first(_starting_snap, tag="status=STARTING")
    if not os.getenv("PYTEST_CURRENT_TEST"):
        _preimp_t0 = time.monotonic()
        try:
            import crypto_trading.leg3_shadow_observer as _pre_l3
            import portfolio.regime_risk_allocator as _pre_rra
            _ = (getattr(_pre_l3, "_load_daily_close_panel", None), getattr(_pre_rra, "allocate_regime_sleeve_budgets", None))
            if hasattr(mgr, "_load_cached_daily_close_panel"):
                _warm_df = mgr._load_cached_daily_close_panel()
                _warm_rows = int(len(_warm_df)) if _warm_df is not None else 0
            else:
                _warm_rows = 0
            _emit_log(bot_logger, "info", f"[CRYPTO_PREIMPORT_WARM] elapsed_ms={(time.monotonic() - _preimp_t0) * 1000.0:.1f} daily_panel_rows={_warm_rows}")
        except Exception as _preimp_exc:
            _emit_log(bot_logger, "warning", f"[CRYPTO_PREIMPORT_WARN] {_preimp_exc}")
    if _adapter is not None and _recon_svc is not None:
        _recon_ok = _sync_headless_reconciliation(mgr, _adapter, _recon_svc, mode_str, bot_logger)
        _emit_log(bot_logger, "info", f"[CRYPTO_EXCHANGE_ATTACHED] mode={mode_str} adapter={type(_adapter).__name__} reconciled={_recon_ok}")
    _live_entry_blocked = False
    def _check_live_entry_guard() -> bool:
        if "LIVE" not in str(mode_str or "").upper():
            return False
        _ap_p = BASE_DIR / "data_persistence" / "approved_crypto_profiles.json"
        if not _ap_p.exists():
            return True
        try:
            _ap_cfg = json.loads(_ap_p.read_text(encoding="utf-8"))
            return _ap_cfg.get("live_order_entry_approved") is not True
        except Exception as _lg_exc:
            _emit_log(bot_logger, "warning", f"[LIVE_ENTRY_GUARD_WARN] {_lg_exc}")
            return True

    if _check_live_entry_guard():
        _live_entry_blocked = True
        from datetime import datetime as _dt, timezone as _tz
        _halt_ts = _dt.now(_tz.utc)
        for _bt in getattr(mgr, "bots", {}).values():
            _rm = getattr(_bt, "risk_manager", None)
            if _rm is not None:
                _rm.is_halted = True
                _rm.halted_at = _halt_ts
                _rm.kill_switch_triggered = True
                setattr(_rm, "_halted_by_live_guard", True)
        _emit_log(bot_logger, "warning", "[LIVE_ENTRY_GUARD] approved_crypto_profiles.json live_order_entry_approved is not True -> LIVE new entries blocked (fail-closed)")
    restored_init = restore_paper_state_from_heartbeat(mgr, out_path, mode_str) if manager is None else None
    if manager is None:
        _restored_risk_n = restore_runtime_risk_state_from_heartbeat(mgr, out_path, mode_str)
        if _restored_risk_n > 0:
            _emit_log(bot_logger, "info", f"[CRYPTO_RATCHET_RESTORED] restored={_restored_risk_n} mode={mode_str}")

    initial_rows = mgr.status_summary()
    n_init = max(1, len(initial_rows))
    initial_eq = restored_init if restored_init is not None else (
        sum(
            float(r.get("equity_usdt") or r.get("balance_usdt") or 0.0)
            for r in initial_rows
        )
        / n_init
    )
    start_msg = (
        f"[CRYPTO_START] mode={mode_str} profile={os.getenv('CRYPTO_STRATEGY_PROFILE', '')} "
        f"symbols={','.join(syms)} initial_equity={initial_eq:.2f} USDT heartbeat_file={out_path}"
    )
    _emit_log(bot_logger, "info", start_msg)

    _export_interval = max(60.0, float(os.getenv("CRYPTO_PNL_EXPORT_INTERVAL_SEC", "300") or "300"))
    _last_export_ts = 0.0
    _last_leg3_refresh_ts = 0.0
    _export_running = {"active": False}
    _export_lock = threading.Lock()
    _statarb_runner = None
    _statarb_rejected_by_profiles = False
    try:
        _ap_sa_path = BASE_DIR / "data_persistence" / "approved_crypto_profiles.json"
        if _ap_sa_path.is_file():
            _ap_sa_cfg = json.loads(_ap_sa_path.read_text(encoding="utf-8"))
            _sa_audit = _ap_sa_cfg.get("stage2_research_audit") or {}
            _sa_rej = _sa_audit.get("rejected_falsified") or []
            if any(
                isinstance(_r, dict) and str(_r.get("symbol") or "").strip() == "CrossSectionalStatArbRunner"
                for _r in _sa_rej
            ):
                _statarb_rejected_by_profiles = True
    except Exception as _sa_chk_exc:
        _emit_log(bot_logger, "debug", f"[STATARB_PROFILE_CHECK_SKIP] {_sa_chk_exc}")
    _statarb_force_override = os.getenv("CROSS_SECTIONAL_STATARB_FORCE_OVERRIDE", "false").strip().lower() in ("1", "true", "yes", "on")
    if (
        manager is None
        and not os.getenv("PYTEST_CURRENT_TEST")
        and os.getenv("CROSS_SECTIONAL_STATARB_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    ):
        if _statarb_rejected_by_profiles and not _statarb_force_override:
            _emit_log(bot_logger, "warning", "[STATARB_BLOCKED_BY_APPROVED_PROFILES] CrossSectionalStatArbRunner is rejected_falsified in approved_crypto_profiles.json -> startup blocked")
        else:
            try:
                from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner
                _sa_om = getattr(next(iter(getattr(mgr, "bots", {}).values()), None), "order_manager", None)
                _sa_interval = float(os.getenv("STATARB_REBALANCE_INTERVAL_SEC", str(24.0 * 3600.0)) or (24.0 * 3600.0))
                _sa_max_leg_loss = float(os.getenv("STATARB_MAX_LEG_LOSS_USDT", "8.0") or "8.0")
                _statarb_runner = CrossSectionalStatArbRunner(
                    excluded_symbols=syms,
                    order_manager=_sa_om,
                    rebalance_interval_sec=_sa_interval,
                    max_leg_loss_usdt=_sa_max_leg_loss,
                )
            except Exception as _sa_exc:
                _emit_log(bot_logger, "warning", f"[STATARB_INIT_WARN] {_sa_exc}")
    _all_managed_syms: set[str] = set(syms)
    for _mb_key, _mb_obj in (getattr(mgr, "bots", None) or {}).items():
        _mb_sym = str(getattr(_mb_obj, "symbol", None) or _mb_key or "").strip()
        if _mb_sym:
            _all_managed_syms.add(_mb_sym)
    if _statarb_runner is not None:
        _all_managed_syms.update(getattr(_statarb_runner, "universe", ()) or ())
    if (
        os.getenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
        and os.getenv("CRYPTO_SLEEVE_C_FULL_UNIVERSE", "false").strip().lower() in ("1", "true", "yes", "on")
        and os.getenv("CRYPTO_VENUE", "BINANCE_TESTNET").strip().upper() != "BITUNIX_LIVE"
    ):
        try:
            from crypto_trading.leg3_shadow_observer import SYMBOLS_12
            for _s12 in SYMBOLS_12:
                _s12_u = str(_s12).strip().upper()
                if "/" not in _s12_u and _s12_u.endswith("USDT") and len(_s12_u) > 4:
                    _s12_u = f"{_s12_u[:-4]}/USDT"
                _all_managed_syms.add(_s12_u)
        except Exception as _s12_exc:
            _emit_log(bot_logger, "warning", f"[SLEEVE_C_UNIVERSE_WARN] {_s12_exc}")
    if _adapter is not None:
        _enforce_exchange_leverage(_adapter, sorted(_all_managed_syms), bot_logger, settings=settings)
        _reap_first_bot = next(iter(getattr(mgr, "bots", {}).values()), None)
        _reap_om = getattr(_reap_first_bot, "order_manager", None)
        _reap_sync = getattr(_reap_first_bot, "sync", None)
        _reap_unmanaged_orphan_positions(_adapter, _all_managed_syms, mode_str, bot_logger, order_manager=_reap_om, sync_service=_reap_sync)
    _p170_prof_path = BASE_DIR / "data_persistence" / "approved_crypto_profiles.json"
    _p170_prof_mtime = _p170_prof_path.stat().st_mtime if _p170_prof_path.exists() else 0.0
    _p419_proc_start_ts = time.time()
    cycle = 0
    last_snap: dict[str, Any] = {}
    while True:
        cycle += 1
        if _adapter is not None and _recon_svc is not None:
            _sync_headless_reconciliation(mgr, _adapter, _recon_svc, mode_str, bot_logger)
            if cycle % 10 == 0 and getattr(mgr, "external_positions_notional", None):
                _reap_b = next(iter(getattr(mgr, "bots", {}).values()), None)
                _reap_unmanaged_orphan_positions(
                    _adapter,
                    _all_managed_syms,
                    mode_str,
                    bot_logger,
                    order_manager=getattr(_reap_b, "order_manager", None),
                    sync_service=getattr(_reap_b, "sync", None),
                )
        try:
            step_results = mgr.step_all()
            if isinstance(step_results, dict):
                _skipped_gate = []
                for _rsym, _rinfo in step_results.items():
                    if isinstance(_rinfo, dict) and _rinfo.get("ok") is False:
                        _emit_log(
                            bot_logger,
                            "error",
                            f"[CRYPTO_STEP_ERROR] cycle={cycle} symbol={_rsym} error={_rinfo.get('error')}",
                        )
                    elif isinstance(_rinfo, dict) and _rinfo.get("skipped_by_portfolio_gate"):
                        _skipped_gate.append(f"{_rsym}({_rinfo.get('reason')})")
                if _skipped_gate and (cycle == 1 or cycle % 60 == 0):
                    _emit_log(
                        bot_logger,
                        "warning",
                        f"[CRYPTO_PORTFOLIO_GATE_SKIP] cycle={cycle} skipped={', '.join(_skipped_gate)}",
                    )
        except Exception as exc:
            err_msg = f"[CRYPTO_CYCLE_ERROR] cycle={cycle} error={exc}"
            _emit_log(bot_logger, "error", err_msg)
        if _statarb_runner is not None:
            try:
                _cur_eq = float((last_snap or {}).get("total_equity_usdt") or initial_eq or 0.0)
                if hasattr(_statarb_runner, "check_and_cut_losers"):
                    _statarb_runner.check_and_cut_losers(
                        adapter=_adapter,
                        recon_svc=_recon_svc,
                        account_equity=_cur_eq,
                        mode_str=mode_str,
                        bot_logger=bot_logger,
                    )
                if not _live_entry_blocked:
                    _statarb_runner.maybe_rebalance(
                        adapter=_adapter,
                        recon_svc=_recon_svc,
                        account_equity=_cur_eq,
                        mode_str=mode_str,
                        bot_logger=bot_logger,
                    )
            except Exception as _sa_run_exc:
                _emit_log(bot_logger, "warning", f"[STATARB_RUN_WARN] {_sa_run_exc}")
        snap_ok = False
        try:
            last_snap = build_pnl_snapshot(
                mgr,
                initial_total_equity=initial_eq,
                cycle=cycle,
                trading_mode=mode_str,
                exchange_equity_usdt=getattr(_recon_svc, "_last_remote_equity", None),
            )
            snap_ok = True
        except Exception as _snap_exc:
            snap_err = f"[CRYPTO_SNAPSHOT_ERROR] cycle={cycle} error={_snap_exc}"
            _emit_log(bot_logger, "error", snap_err)
        if snap_ok:
            _write_hb_local_first(last_snap, tag=f"cycle={cycle}")
        if "LIVE" in str(mode_str or "").upper():
            _now_blocked = _check_live_entry_guard()
            if _now_blocked != _live_entry_blocked:
                _live_entry_blocked = _now_blocked
                from datetime import datetime as _dt, timezone as _tz
                for _bt in getattr(mgr, "bots", {}).values():
                    _rm = getattr(_bt, "risk_manager", None)
                    if _rm is not None:
                        if _live_entry_blocked:
                            _rm.is_halted = True
                            _rm.kill_switch_triggered = True
                            _rm.halted_at = _dt.now(_tz.utc)
                            setattr(_rm, "_halted_by_live_guard", True)
                        elif bool(getattr(_rm, "_halted_by_live_guard", False)):
                            _rm.is_halted = False
                            _rm.kill_switch_triggered = False
                            setattr(_rm, "_halted_by_live_guard", False)
                _emit_log(bot_logger, "warning", f"[LIVE_ENTRY_GUARD_POLL] live_entry_blocked={_live_entry_blocked}")
        now_mono = time.monotonic()
        if _last_export_ts == 0.0 or (now_mono - _last_export_ts) >= _export_interval:
            _last_export_ts = now_mono
            def _bg_export_pnl() -> None:
                nonlocal _last_leg3_refresh_ts
                try:
                    from scripts.export_crypto_pnl_to_drive import export_crypto_pnl_to_drive
                    export_crypto_pnl_to_drive()
                    from crypto_trading.execution_drift_monitor import refresh_execution_drift_report
                    refresh_execution_drift_report(runtime_telemetry=(last_snap or {}).get("execution_quality"))
                    if not os.getenv("PYTEST_CURRENT_TEST") and (_last_leg3_refresh_ts == 0.0 or (time.monotonic() - _last_leg3_refresh_ts) >= 1800.0):
                        from crypto_trading.leg3_shadow_observer import update_leg3_shadow_log
                        update_leg3_shadow_log(BASE_DIR)
                        _last_leg3_refresh_ts = time.monotonic()
                except Exception as _exp_exc:
                    _emit_log(bot_logger, "warning", f"[CRYPTO_PNL_EXPORT_WARN] {_exp_exc}")
                finally:
                    with _export_lock:
                        _export_running["active"] = False
            with _export_lock:
                if not _export_running["active"]:
                    _export_running["active"] = True
                    threading.Thread(target=_bg_export_pnl, name="crypto-pnl-export", daemon=True).start()
        if snap_ok:
            sign = "+" if last_snap["pnl_usdt"] >= 0 else ""
            sym_details = " | ".join(
                f"{s['symbol']}({s['strategy']}):side={s['position_side']},qty={s['position']},eq={s['equity_usdt']},fee={s['entry_fee_usdt']}"
                for s in last_snap.get("symbols", [])
            )
            cycle_msg = (
                f"[CRYPTO_PNL] cycle={cycle} mode={mode_str} "
                f"equity={last_snap['total_equity_usdt']:.2f} USDT "
                f"pnl={sign}{last_snap['pnl_usdt']:.2f} USDT ({sign}{last_snap['pnl_pct']:.2f}%) | {sym_details}"
            )
            _emit_log(bot_logger, "info", cycle_msg)
        if iterations is None:
            _p419_flags = [BASE_DIR / "data_persistence" / "crypto_restart_request.flag"]
            try:
                from notifications.line_notifier import resolve_local_state_dir as _p419_state_dir
                _p419_flags.insert(0, _p419_state_dir() / "crypto_restart_request.flag")
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at headless_crypto_bot.py:1149: %s", type(_silent_exc).__name__, _silent_exc)
            if _should_consume_crypto_restart_flag(_p419_proc_start_ts, _p419_flags):
                _emit_log(bot_logger, "warning", "[CRYPTO_GRACEFUL_RESTART] Restart flag detected -> exiting cleanly for watchdog reload")
                break
        if iterations is None and _p170_prof_path.exists():
            try:
                _cur_mt = _p170_prof_path.stat().st_mtime
                if _cur_mt > _p170_prof_mtime + 1.0:
                    _all_flat = all(
                        str(getattr(_b, "position_side", "FLAT") or "FLAT").upper() == "FLAT"
                        for _b in getattr(mgr, "bots", {}).values()
                    )
                    if _all_flat:
                        _emit_log(bot_logger, "warning", "[CRYPTO_PROFILE_DRIFT_RELOAD] approved_crypto_profiles.json updated while all directional bots FLAT -> exiting cleanly for scheduler reload")
                        break
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at headless_crypto_bot.py:1165: %s", type(_silent_exc).__name__, _silent_exc)
        if iterations is not None and cycle >= iterations:
            break
        time.sleep(effective_interval)

    return last_snap


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Zero-UI Crypto Trading Runner")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols, e.g. BTC/USDT,ETH/USDT")
    parser.add_argument("--interval-sec", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=0, help="0 = run 24/7 continuously")
    parser.add_argument("--status-file", type=str, default="")
    args = parser.parse_args()
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] or None
    iters = args.iterations if args.iterations > 0 else None
    interval = args.interval_sec if args.interval_sec is not None else resolve_default_interval_sec()
    run_headless_crypto(
        symbols=syms,
        interval_sec=interval,
        iterations=iters,
        status_path=args.status_file or None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
