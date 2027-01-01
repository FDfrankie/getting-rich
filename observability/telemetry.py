"""Four-domain & Seven-domain Observability & Degraded Component Diagnostics."""
from __future__ import annotations

from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping

from quant_core.settings import is_auto_submit_enabled

_logger = logging.getLogger(__name__)
_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data_persistence"
_QUARANTINED_STAGES = frozenset({"RESEARCH_ONLY", "QUARANTINED", "REJECTED", "ARCHIVED"})


_P327_OBS_GOV_HARDENED = True
_P399_TELEMETRY_GUARD = True
_P671_TELEMETRY_HARDENING = True


def _safe_float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return num if math.isfinite(num) else default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(num):
        return default
    try:
        return int(num)
    except (TypeError, ValueError, OverflowError):
        return default


def build_platform_observability_report(
    *,
    brain_metrics: Mapping[str, Any] | None = None,
    model_metrics: Mapping[str, Any] | None = None,
    trading_metrics: Mapping[str, Any] | None = None,
    taiwan_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    bm = dict(brain_metrics) if isinstance(brain_metrics, Mapping) else {}
    mm = dict(model_metrics) if isinstance(model_metrics, Mapping) else {}
    tm = dict(trading_metrics) if isinstance(trading_metrics, Mapping) else {}
    tw = dict(taiwan_metrics) if isinstance(taiwan_metrics, Mapping) else {}

    unknown_sub_cnt = _safe_int(bm.get("unknown_submission_count"), 0)
    unknown_ord_cnt = _safe_int(tm.get("unknown_orders"), 0)
    pos_mismatch_cnt = _safe_int(tm.get("position_mismatch"), 0)
    tw_univ_cnt = _safe_int(tw.get("universe_size"), 0)

    degraded_components: list[dict[str, str]] = []
    if unknown_sub_cnt > 0:
        degraded_components.append({"component": "BRAIN_SUBMISSION", "reason": "UNRESOLVED_UNKNOWN_SUBMISSION"})
    if not bool(mm.get("manifest_validity", True)):
        degraded_components.append({"component": "MODEL_GOVERNANCE", "reason": "INVALID_MODEL_MANIFEST"})
    if unknown_ord_cnt > 0 or pos_mismatch_cnt > 0:
        degraded_components.append({"component": "TRADING_RECONCILIATION", "reason": "UNKNOWN_ORDERS_OR_POSITION_MISMATCH"})
    if tw_univ_cnt < 200:
        degraded_components.append({"component": "TAIWAN_UNIVERSE", "reason": "UNIVERSE_BELOW_200_SYMBOLS"})

    overall_status = "HEALTHY" if not degraded_components else "DEGRADED"
    return {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "degraded_components": degraded_components,
        "domains": {
            "brain": {
                "queue_depth": _safe_int(bm.get("queue_depth"), 0),
                "running_workers": _safe_int(bm.get("running_workers"), 1),
                "candidate_inventory": _safe_int(bm.get("candidate_inventory"), 0),
                "submitted_count": _safe_int(bm.get("submitted_count"), 0),
                "unknown_submission_count": unknown_sub_cnt,
            },
            "models": {
                "manifest_validity": bool(mm.get("manifest_validity", True)),
                "rolling_rank_ic": _safe_float(mm.get("rolling_rank_ic"), default=None),
                "rolling_sharpe": _safe_float(mm.get("rolling_sharpe"), default=None),
                "shadow_pnl": _safe_float(mm.get("shadow_pnl"), default=0.0),
            },
            "trading": {
                "unknown_orders": unknown_ord_cnt,
                "duplicate_orders": _safe_int(tm.get("duplicate_orders"), 0),
                "position_mismatch": pos_mismatch_cnt,
            },
            "taiwan": {
                "universe_size": tw_univ_cnt,
                "fundamental_lag_violations": _safe_int(tw.get("fundamental_lag_violations"), 0),
            },
        },
    }


def _validate_active_model_and_profile_artifacts(data_root: Path) -> dict[str, Any]:
    """Validate real active model artifacts under models/ and approved_crypto_profiles.json."""
    verified_artifacts: list[str] = []
    archived_manifests: list[str] = []
    failed_artifacts: list[str] = []
    approved_profiles_count = 0
    live_order_entry_approved: bool | None = None

    models_dir = data_root / "models"
    if models_dir.is_dir():
        try:
            from model_governance.governance import (
                normalize_manifest_fields,
                resolve_manifest_path,
                sha256_file,
                validate_model_manifest,
            )
        except Exception as exc:
            _logger.debug("model_governance import failed: %s", exc)
            return {
                "manifest_valid": False,
                "verified_artifacts": verified_artifacts,
                "archived_manifests": archived_manifests,
                "failed_artifacts": ["model_governance_import_error"],
                "approved_profiles_count": approved_profiles_count,
                "live_order_entry_approved": live_order_entry_approved,
            }

        model_exts = {".joblib", ".pt", ".pth", ".pkl", ".bin"}
        matched_manifests: set[Path] = set()
        for model_file in sorted(p for p in models_dir.iterdir() if p.is_file() and p.suffix.lower() in model_exts):
            dec = validate_model_manifest(model_file, require_inference_approval=True)
            resolved_mf = resolve_manifest_path(model_file)
            if not dec.allowed and dec.status == "MANIFEST_MISSING" and model_file.name == "crypto_lgbm_weights.joblib":
                alt_mf = models_dir / "crypto_lgbm_manifest.json"
                if alt_mf.exists():
                    resolved_mf = alt_mf
                    try:
                        raw_mf = json.loads(alt_mf.read_text(encoding="utf-8-sig"))
                        if isinstance(raw_mf, dict):
                            mf = normalize_manifest_fields(raw_mf)
                            stage = str(mf.get("deployment_stage") or "").strip().upper()
                            expected_hash = mf.get("weights_sha256") or mf.get("artifact_sha256") or mf.get("sha256")
                            actual_hash = sha256_file(model_file)
                            ok_alt = (
                                not mf.get("is_synthetic")
                                and not mf.get("synthetic_data")
                                and stage not in _QUARANTINED_STAGES
                                and mf.get("approved_for_inference") is True
                                and isinstance(expected_hash, str)
                                and bool(expected_hash.strip())
                                and expected_hash.strip().isascii()
                                and hmac.compare_digest(actual_hash.lower(), expected_hash.strip().lower())
                            )
                            dec_allowed = ok_alt
                        else:
                            dec_allowed = False
                    except Exception as exc:
                        _logger.debug("Alternate manifest validation failed for %s: %s", alt_mf.name, exc)
                        dec_allowed = False
                else:
                    dec_allowed = False
            else:
                dec_allowed = bool(dec.allowed)

            if resolved_mf.exists():
                matched_manifests.add(resolved_mf.resolve())
            if dec_allowed:
                verified_artifacts.append(model_file.name)
            else:
                failed_artifacts.append(model_file.name)

        for mf_path in sorted(models_dir.glob("*_manifest.json")):
            if mf_path.resolve() in matched_manifests:
                continue
            try:
                raw_mf = json.loads(mf_path.read_text(encoding="utf-8-sig"))
                stage = str(raw_mf.get("deployment_stage") or "").strip().upper() if isinstance(raw_mf, dict) else ""
                if stage in _QUARANTINED_STAGES:
                    archived_manifests.append(mf_path.name)
                else:
                    failed_artifacts.append(mf_path.name)
            except Exception as exc:
                _logger.debug("Orphan manifest parse failed for %s: %s", mf_path.name, exc)
                failed_artifacts.append(mf_path.name)

    profiles_path = data_root / "approved_crypto_profiles.json"
    if profiles_path.is_file():
        try:
            raw_profiles = json.loads(profiles_path.read_text(encoding="utf-8-sig"))
            profiles = raw_profiles.get("profiles") if isinstance(raw_profiles, dict) else None
            valid_profiles = (
                isinstance(profiles, list)
                and len(profiles) > 0
                and all(
                    isinstance(item, dict)
                    and bool(str(item.get("strategy_name") or "").strip())
                    and bool(str(item.get("symbol") or "").strip())
                    and str(item.get("verdict") or "").upper() in {"PROMOTE", "PAPER_ONLY"}
                    for item in profiles
                )
            )
            if valid_profiles:
                approved_profiles_count = len(profiles)
                live_order_entry_approved = raw_profiles.get("live_order_entry_approved") is True
                verified_artifacts.append(profiles_path.name)
            else:
                failed_artifacts.append(profiles_path.name)
        except Exception as exc:
            _logger.debug("Approved crypto profiles validation failed: %s", exc)
            failed_artifacts.append(profiles_path.name)

    return {
        "manifest_valid": len(failed_artifacts) == 0,
        "verified_artifacts": verified_artifacts,
        "archived_manifests": archived_manifests,
        "failed_artifacts": failed_artifacts,
        "approved_profiles_count": approved_profiles_count,
        "live_order_entry_approved": live_order_entry_approved,
    }


def build_seven_domain_observability(
    state: Any,
    *,
    data_dir: str | Path | None = None,
    default_symbol: str = "BTC/USDT",
) -> dict[str, Any]:
    """Build real 7-domain observability payload (brain, models, trading, taiwan, risk, execution, notifications)."""
    now_dt = datetime.now(timezone.utc)
    data_root = Path(str(data_dir).strip()) if (data_dir is not None and str(data_dir).strip()) else _DEFAULT_DATA_DIR
    try:
        queue_depth = int(state.brain_job_queue.queue_depth())
    except Exception as exc:
        _logger.debug("queue_depth unavailable: %s", exc)
        queue_depth = 0
    vault_rows: list[dict[str, Any]] = []
    try:
        vault_rows = list(state.alpha_vault.list_alphas() or [])
        candidate_inventory = len(vault_rows)
    except Exception as exc:
        _logger.debug("alpha_vault.list_alphas unavailable: %s", exc)
        candidate_inventory = 0
    unknown_submission_count = sum(
        1 for r in vault_rows if isinstance(r, Mapping) and "UNKNOWN" in str(r.get("status", "")).upper()
    )
    try:
        submitted_count = int(state.brain_client.get_daily_submission_count())
    except Exception as exc:
        _logger.debug("brain_client.get_daily_submission_count unavailable: %s", exc)
        submitted_count = 0

    bot = getattr(state, "active_bot", None)
    rm = getattr(bot, "risk_manager", None) if bot is not None else None
    recon_svc = getattr(state, "reconciliation_service", None)
    try:
        latest_rec = recon_svc.get_latest_result() if (recon_svc and callable(getattr(recon_svc, "get_latest_result", None))) else None
    except Exception as exc:
        _logger.debug("reconciliation_service.get_latest_result unavailable: %s", exc)
        latest_rec = None
    try:
        recon_snap = state._parse_recon_snapshot(now_dt) if callable(getattr(state, "_parse_recon_snapshot", None)) else None
    except Exception as exc:
        _logger.debug("_parse_recon_snapshot unavailable: %s", exc)
        recon_snap = None

    unknown_orders = _safe_int(latest_rec.get("unknown_order_count", 0), 0) if isinstance(latest_rec, Mapping) else 0
    duplicate_orders = _safe_int(latest_rec.get("duplicate_order_count", 0), 0) if isinstance(latest_rec, Mapping) else 0
    pos_mismatch = (
        0
        if (not isinstance(latest_rec, Mapping) or latest_rec.get("in_sync", True))
        else (_safe_int(latest_rec.get("discrepancy_count", 1), 1) or 1)
    )
    shadow_pnl = _safe_float(getattr(bot, "unrealized_pnl", getattr(bot, "total_pnl", 0.0)), default=0.0) if bot is not None else 0.0

    try:
        tw_universe_size = len(state.tw_universe.search(limit=2500))
        tw_official_cnt = len(state.tw_universe.current_equities(limit=2500))
        fundamental_lag_violations = int(getattr(state.tw_universe, "fundamental_lag_violations", 0) or 0)
    except Exception as exc:
        _logger.debug("tw_universe lookup unavailable: %s", exc)
        tw_universe_size = 0
        tw_official_cnt = 0
        fundamental_lag_violations = 0

    artifact_report = _validate_active_model_and_profile_artifacts(data_root)
    manifest_valid = bool(artifact_report["manifest_valid"])

    obs = build_platform_observability_report(
        brain_metrics={
            "queue_depth": queue_depth,
            "running_workers": _safe_int(getattr(getattr(state, "brain_job_queue", None), "num_workers", 1), 1),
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

    _jq = getattr(state, "brain_job_queue", None)
    try:
        _worker_alive = bool(_jq.worker_alive()) if (_jq is not None and callable(getattr(_jq, "worker_alive", None))) else False
    except Exception as exc:
        _logger.debug("brain_job_queue.worker_alive unavailable: %s", exc)
        _worker_alive = False
    _miner = getattr(state, "alpha_miner", None)
    obs["domains"]["brain"].update(
        {
            "worker_alive": _worker_alive,
            "auto_submit_enabled": is_auto_submit_enabled(),
            "total_mined": _safe_int(getattr(_miner, "total_mined", 0), 0),
            "total_accepted": _safe_int(getattr(_miner, "total_accepted", 0), 0),
        }
    )
    obs["domains"]["models"].update(
        {
            "active_strategy": str(getattr(state, "bot_strategy_name", "momentum")),
            "verified_artifacts": artifact_report["verified_artifacts"],
            "archived_manifests": artifact_report["archived_manifests"],
            "failed_artifacts": artifact_report["failed_artifacts"],
            "approved_profiles_count": artifact_report["approved_profiles_count"],
            "live_order_entry_approved": artifact_report["live_order_entry_approved"],
        }
    )
    obs["domains"]["trading"].update(
        {
            "execution_mode": str(getattr(state, "execution_mode", "LOCAL_PAPER")),
            "bot_running": bool(getattr(state, "bot_running", False)),
            "symbol": str(getattr(bot, "symbol", default_symbol)) if bot is not None else default_symbol,
            "position": _safe_float(getattr(bot, "position", 0.0), default=0.0) if bot is not None else 0.0,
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
    raw_cap = getattr(rm, "current_capital", None) if rm is not None else None
    if raw_cap is None and bot is not None:
        raw_cap = getattr(bot, "balance_usdt", 0.0)
    obs["domains"]["risk"] = {
        "is_halted": is_halted,
        "halt_reason": getattr(rm, "halt_reason", None) if rm is not None else None,
        "current_capital": _safe_float(raw_cap, default=0.0),
        "peak_capital": _safe_float(getattr(rm, "peak_capital", 0.0), default=0.0) if rm is not None else 0.0,
        "daily_pnl": _safe_float(getattr(rm, "daily_pnl", 0.0), default=0.0) if rm is not None else 0.0,
        "max_drawdown_pct": _safe_float(getattr(rm, "max_drawdown_pct", 0.0), default=0.0) if rm is not None else 0.0,
    }
    if is_halted:
        obs["degraded_components"].append({"component": "RISK_MANAGER", "reason": "TRADING_HALTED"})
        obs["overall_status"] = "DEGRADED"

    recent_orders_cnt = 0
    try:
        sync_obj = getattr(bot, "sync", None) if bot is not None else None
        if sync_obj is not None and hasattr(sync_obj, "get_recent_orders"):
            recent_orders_cnt = len(sync_obj.get_recent_orders(limit=50) or [])
    except Exception as exc:
        _logger.debug("recent_orders lookup unavailable: %s", exc)
        recent_orders_cnt = 0

    manual_locked = False
    try:
        mc = getattr(bot, "manual_controller", None) if bot is not None else None
        if mc is not None and hasattr(mc, "is_symbol_locked"):
            manual_locked = bool(mc.is_symbol_locked(getattr(bot, "symbol", default_symbol)))
    except Exception as exc:
        _logger.debug("manual_controller lock lookup unavailable: %s", exc)
        manual_locked = False

    _tc = getattr(state, "testnet_client", None)
    _bc = getattr(state, "bitunix_client", None)
    obs["domains"]["execution"] = {
        "execution_mode": str(getattr(state, "execution_mode", "LOCAL_PAPER")),
        "testnet_connected": bool(getattr(_tc, "is_connected", False)),
        "testnet_mock_mode": bool(getattr(_tc, "mock_mode", True)),
        "bitunix_live": bool(getattr(_bc, "is_live", False)),
        "recent_orders_count": recent_orders_cnt,
        "manual_locked": manual_locked,
    }

    try:
        from notifications.alert_manager import _DEFAULT_ALERT_MANAGER

        recent_alerts = _DEFAULT_ALERT_MANAGER.recent_alerts(limit=50)
        notif_domain = {
            "webhook_configured": bool(os.getenv("ALERT_WEBHOOK_URL", "").strip()),
            "cooldown_seconds": _safe_float(_DEFAULT_ALERT_MANAGER.cooldown_seconds, default=300.0),
            "recent_alert_count": len(recent_alerts),
            "recent_alerts": [
                {
                    "category": a.category,
                    "severity": a.severity.value,
                    "message": a.message,
                    "timestamp": a.timestamp,
                }
                for a in recent_alerts[-10:]
            ],
            "status": "ACTIVE" if recent_alerts else "IDLE",
        }
    except Exception as exc:
        _logger.debug("notifications telemetry unavailable: %s", exc)
        notif_domain = {
            "webhook_configured": False,
            "cooldown_seconds": 300.0,
            "recent_alert_count": 0,
            "recent_alerts": [],
            "status": "UNAVAILABLE",
        }
    obs["domains"]["notifications"] = notif_domain
    return obs
