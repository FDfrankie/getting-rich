"""Four-domain & Seven-domain Observability & Degraded Component Diagnostics."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Mapping

from quant_core.settings import is_auto_submit_enabled


def build_platform_observability_report(
    *,
    brain_metrics: Mapping[str, Any] | None = None,
    model_metrics: Mapping[str, Any] | None = None,
    trading_metrics: Mapping[str, Any] | None = None,
    taiwan_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    bm = dict(brain_metrics or {})
    mm = dict(model_metrics or {})
    tm = dict(trading_metrics or {})
    tw = dict(taiwan_metrics or {})

    degraded_components: list[dict[str, str]] = []
    if int(bm.get("unknown_submission_count") or 0) > 0:
        degraded_components.append({"component": "BRAIN_SUBMISSION", "reason": "UNRESOLVED_UNKNOWN_SUBMISSION"})
    if not bool(mm.get("manifest_validity", True)):
        degraded_components.append({"component": "MODEL_GOVERNANCE", "reason": "INVALID_MODEL_MANIFEST"})
    if int(tm.get("unknown_orders") or 0) > 0 or int(tm.get("position_mismatch") or 0) > 0:
        degraded_components.append({"component": "TRADING_RECONCILIATION", "reason": "UNKNOWN_ORDERS_OR_POSITION_MISMATCH"})
    if int(tw.get("universe_size") or 0) < 200:
        degraded_components.append({"component": "TAIWAN_UNIVERSE", "reason": "UNIVERSE_BELOW_200_SYMBOLS"})

    overall_status = "HEALTHY" if not degraded_components else "DEGRADED"
    return {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "degraded_components": degraded_components,
        "domains": {
            "brain": {
                "queue_depth": int(bm.get("queue_depth", 0)),
                "running_workers": int(bm.get("running_workers", 1)),
                "candidate_inventory": int(bm.get("candidate_inventory", 0)),
                "submitted_count": int(bm.get("submitted_count", 0)),
                "unknown_submission_count": int(bm.get("unknown_submission_count", 0)),
            },
            "models": {
                "manifest_validity": bool(mm.get("manifest_validity", True)),
                "rolling_rank_ic": float(mm["rolling_rank_ic"]) if mm.get("rolling_rank_ic") is not None else None,
                "rolling_sharpe": float(mm["rolling_sharpe"]) if mm.get("rolling_sharpe") is not None else None,
                "shadow_pnl": float(mm["shadow_pnl"]) if mm.get("shadow_pnl") is not None else 0.0,
            },
            "trading": {
                "unknown_orders": int(tm.get("unknown_orders", 0)),
                "duplicate_orders": int(tm.get("duplicate_orders", 0)),
                "position_mismatch": int(tm.get("position_mismatch", 0)),
            },
            "taiwan": {
                "universe_size": int(tw.get("universe_size") or 0),
                "fundamental_lag_violations": int(tw.get("fundamental_lag_violations", 0)),
            },
        },
    }


def build_seven_domain_observability(
    state: Any,
    *,
    data_dir: str | Path = "data",
    default_symbol: str = "BTC/USDT",
) -> dict[str, Any]:
    """Build real 7-domain observability payload (brain, models, trading, taiwan, risk, execution, notifications)."""
    now_dt = datetime.now(timezone.utc)
    try:
        queue_depth = int(state.brain_job_queue.queue_depth())
    except Exception:
        queue_depth = 0
    vault_rows: list[dict[str, Any]] = []
    try:
        vault_rows = list(state.alpha_vault.list_alphas() or [])
        candidate_inventory = len(vault_rows)
    except Exception:
        candidate_inventory = 0
    unknown_submission_count = sum(
        1 for r in vault_rows if "UNKNOWN" in str(r.get("status", "")).upper()
    )
    try:
        submitted_count = int(state.brain_client.get_daily_submission_count())
    except Exception:
        submitted_count = 0

    bot = getattr(state, "active_bot", None)
    rm = getattr(bot, "risk_manager", None) if bot is not None else None
    recon_svc = getattr(state, "reconciliation_service", None)
    latest_rec = recon_svc.get_latest_result() if (recon_svc and callable(getattr(recon_svc, "get_latest_result", None))) else None
    recon_snap = state._parse_recon_snapshot(now_dt) if hasattr(state, "_parse_recon_snapshot") else None

    unknown_orders = int(latest_rec.get("unknown_order_count", 0)) if isinstance(latest_rec, dict) else 0
    duplicate_orders = int(latest_rec.get("duplicate_order_count", 0)) if isinstance(latest_rec, dict) else 0
    pos_mismatch = (
        0
        if (not isinstance(latest_rec, dict) or latest_rec.get("in_sync", True))
        else int(latest_rec.get("discrepancy_count", 1) or 1)
    )
    shadow_pnl = float(getattr(bot, "unrealized_pnl", getattr(bot, "total_pnl", 0.0)) or 0.0) if bot is not None else 0.0

    try:
        tw_universe_size = len(state.tw_universe.search(limit=2500))
        tw_official_cnt = len(state.tw_universe.current_equities(limit=2500))
        fundamental_lag_violations = int(getattr(state.tw_universe, "fundamental_lag_violations", 0) or 0)
    except Exception:
        tw_universe_size = 0
        tw_official_cnt = 0
        fundamental_lag_violations = 0

    manifest_valid = True
    try:
        from model_governance.governance import validate_model_manifest

        manifest_path = Path(data_dir) / "models" / "manifest.json"
        if manifest_path.exists():
            manifest_valid = bool(validate_model_manifest(manifest_path).allowed)
    except Exception:
        manifest_valid = True

    obs = build_platform_observability_report(
        brain_metrics={
            "queue_depth": queue_depth,
            "running_workers": getattr(state.brain_job_queue, "num_workers", 1),
            "candidate_inventory": candidate_inventory,
            "submitted_count": submitted_count,
            "unknown_submission_count": unknown_submission_count,
        },
        model_metrics={
            "manifest_validity": manifest_valid,
            "shadow_pnl": shadow_pnl,
        },
        trading_metrics={
            "unknown_orders": unknown_orders,
            "duplicate_orders": duplicate_orders,
            "position_mismatch": pos_mismatch,
        },
        taiwan_metrics={
            "universe_size": tw_universe_size,
            "fundamental_lag_violations": fundamental_lag_violations,
        },
    )

    obs["domains"]["brain"].update(
        {
            "worker_alive": bool(state.brain_job_queue.worker_alive()) if hasattr(state.brain_job_queue, "worker_alive") else False,
            "auto_submit_enabled": is_auto_submit_enabled(),
            "total_mined": int(getattr(state.alpha_miner, "total_mined", 0)),
            "total_accepted": int(getattr(state.alpha_miner, "total_accepted", 0)),
        }
    )
    obs["domains"]["models"].update(
        {
            "active_strategy": str(getattr(state, "bot_strategy_name", "momentum")),
        }
    )
    obs["domains"]["trading"].update(
        {
            "execution_mode": str(getattr(state, "execution_mode", "LOCAL_PAPER")),
            "bot_running": bool(getattr(state, "bot_running", False)),
            "symbol": str(getattr(bot, "symbol", default_symbol)) if bot is not None else default_symbol,
            "position": float(getattr(bot, "position", 0.0) or 0.0) if bot is not None else 0.0,
            "position_side": str(getattr(bot, "position_side", "FLAT") or "FLAT") if bot is not None else "FLAT",
            "reconciliation_status": getattr(recon_snap, "status", "UNKNOWN"),
        }
    )
    obs["domains"]["taiwan"].update(
        {
            "official_equity_count": tw_official_cnt,
            "has_cached_market": bool(getattr(state, "last_taiwan_market", None)),
            "has_cached_report": bool(getattr(state, "last_taiwan_report", "")),
        }
    )

    is_halted = bool(getattr(rm, "is_halted", False)) if rm is not None else False
    obs["domains"]["risk"] = {
        "is_halted": is_halted,
        "halt_reason": getattr(rm, "halt_reason", None) if rm is not None else None,
        "current_capital": float(getattr(rm, "current_capital", getattr(bot, "balance_usdt", 0.0)) or 0.0),
        "peak_capital": float(getattr(rm, "peak_capital", 0.0) or 0.0) if rm is not None else 0.0,
        "daily_pnl": float(getattr(rm, "daily_pnl", 0.0) or 0.0) if rm is not None else 0.0,
        "max_drawdown_pct": float(getattr(rm, "max_drawdown_pct", 0.0) or 0.0) if rm is not None else 0.0,
    }
    if is_halted:
        obs["degraded_components"].append({"component": "RISK_MANAGER", "reason": "TRADING_HALTED"})
        obs["overall_status"] = "DEGRADED"

    recent_orders_cnt = 0
    try:
        sync_obj = getattr(bot, "sync", None) if bot is not None else None
        if sync_obj is not None and hasattr(sync_obj, "get_recent_orders"):
            recent_orders_cnt = len(sync_obj.get_recent_orders(limit=50) or [])
    except Exception:
        recent_orders_cnt = 0

    manual_locked = False
    try:
        mc = getattr(bot, "manual_controller", None) if bot is not None else None
        if mc is not None and hasattr(mc, "is_symbol_locked"):
            manual_locked = bool(mc.is_symbol_locked(getattr(bot, "symbol", default_symbol)))
    except Exception:
        manual_locked = False

    obs["domains"]["execution"] = {
        "execution_mode": str(getattr(state, "execution_mode", "LOCAL_PAPER")),
        "testnet_connected": bool(getattr(state.testnet_client, "is_connected", False)),
        "testnet_mock_mode": bool(getattr(state.testnet_client, "mock_mode", True)),
        "bitunix_live": bool(getattr(state.bitunix_client, "is_live", False)),
        "recent_orders_count": recent_orders_cnt,
        "manual_locked": manual_locked,
    }

    try:
        from notifications.alert_manager import _DEFAULT_ALERT_MANAGER

        recent_alerts = _DEFAULT_ALERT_MANAGER.recent_alerts(limit=50)
        notif_domain = {
            "webhook_configured": bool(os.getenv("ALERT_WEBHOOK_URL", "").strip()),
            "recent_alert_count": len(recent_alerts),
            "status": "ACTIVE" if recent_alerts else "IDLE",
        }
    except Exception:
        notif_domain = {"webhook_configured": False, "recent_alert_count": 0, "status": "UNAVAILABLE"}
    obs["domains"]["notifications"] = notif_domain
    return obs
