from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from notifications.line_v2.formatters import format_quota_summary
from notifications.line_v2.state_store import TAIPEI_TZ, LineStateStore, load_json_safe, resolve_local_state_dir

_P618_LINE_V2_REPORTS = True


def safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError, OverflowError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return int(fv) if math.isfinite(fv) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _freshest_json(candidates: list[Path]) -> tuple[dict[str, Any], Path | None]:
    best_p: Path | None = None
    best_mt = -1.0
    for p in candidates:
        if p.is_file():
            try:
                mt = p.stat().st_mtime
                if mt > best_mt:
                    best_mt = mt
                    best_p = p
            except OSError:
                continue
    if best_p is None:
        return {}, None
    data = load_json_safe(best_p, {})
    return (data if isinstance(data, dict) else {}), best_p


def load_unified_telemetry(
    *,
    repo_root: Path | None = None,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    sdir = Path(state_dir) if state_dir is not None else resolve_local_state_dir()
    dp = root / "data_persistence"

    brain_pending, _ = _freshest_json([sdir / "brain_pending_status.json", dp / "brain_pending_status.json"])
    brain_account = load_json_safe(dp / "brain_account_telemetry.json", {})
    osmosis_plan = load_json_safe(dp / "osmosis_allocation_plan.json", {})
    crypto_hb, _ = _freshest_json([sdir / "crypto_bot_heartbeat.json", dp / "crypto_bot_heartbeat.json"])
    crypto_pnl = load_json_safe(dp / "crypto_pnl_status.json", {})
    feedback = load_json_safe(dp / "continuous_feedback_state.json", {})
    auth_state = load_json_safe(sdir / "brain_auth_state.json", {})

    osmo_scopes = osmosis_plan.get("scopes") if isinstance(osmosis_plan, dict) and isinstance(osmosis_plan.get("scopes"), dict) else {}
    eur_d1 = osmo_scopes.get("EUR_D1") if isinstance(osmo_scopes.get("EUR_D1"), dict) else {}

    plan_eligible = safe_int(osmosis_plan.get("eligible_scope_count"), 0) if isinstance(osmosis_plan, dict) else 0
    platform_osmo = safe_int(brain_account.get("osmosis_eligible_scopes"), 0) if isinstance(brain_account, dict) else 0
    bp_pyr = brain_pending.get("pyramid_coverage") if isinstance(brain_pending.get("pyramid_coverage"), dict) else {}
    platform_pyr_filled = safe_int(brain_account.get("pyramid_filled"), 0) if isinstance(brain_account, dict) else 0
    platform_pyr_total = safe_int(brain_account.get("pyramid_total"), 0) if isinstance(brain_account, dict) else 0

    return {
        "generated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "brain_pending": brain_pending,
        "brain_account": brain_account if isinstance(brain_account, dict) else {},
        "osmosis_plan": osmosis_plan if isinstance(osmosis_plan, dict) else {},
        "crypto_hb": crypto_hb,
        "crypto_pnl": crypto_pnl if isinstance(crypto_pnl, dict) else {},
        "feedback": feedback if isinstance(feedback, dict) else {},
        "auth_state": auth_state if isinstance(auth_state, dict) else {},
        "ssot_parity": {
            "osmosis_plan_eligible_scopes": plan_eligible,
            "osmosis_platform_eligible_scopes": platform_osmo,
            "osmosis_eur_d1_gap_ic_clean": safe_int(eur_d1.get("gap_ic_clean"), 0),
            "blueprint_pyramid_filled": safe_int(bp_pyr.get("filled_pyramids"), 0),
            "blueprint_pyramid_total": safe_int(bp_pyr.get("total_blueprint_pyramids"), 31),
            "platform_pyramid_filled": platform_pyr_filled,
            "platform_pyramid_total": platform_pyr_total,
        },
    }


def format_unified_status_summary(tel: dict[str, Any]) -> str:
    bp = tel.get("brain_pending") or {}
    ba = tel.get("brain_account") or {}
    ms = bp.get("miner_stats") if isinstance(bp.get("miner_stats"), dict) else {}
    hb = tel.get("crypto_hb") or {}
    pnl = tel.get("crypto_pnl") or {}
    rec = pnl.get("reconciliation") if isinstance(pnl.get("reconciliation"), dict) else {}
    auth = tel.get("auth_state") or {}
    par = tel.get("ssot_parity") or {}
    reg = ((hb.get("regime_allocation") or {}).get("regime") or {}).get("regime") or "UNKNOWN"
    bio = bool(auth.get("biometrics_required", False))
    flush_dbg = ((ms.get("last_flush_summary") or {}).get("debug") or {})
    quota_line = format_quota_summary(
        {
            "regular_count": safe_int(flush_dbg.get("already_today"), 0),
            "power_pool_count": safe_int(flush_dbg.get("power_pool_pure_today"), 0),
            "super_alpha_count": safe_int(flush_dbg.get("superalpha_today"), 0),
        }
    )
    return "\n".join(
        [
            f"📊 即時狀態 ({tel.get('generated_at_taipei', '')})",
            f"• BRAIN：{ba.get('level', 'GOLD')} #{safe_int(ba.get('rank'), 0)}｜生物辨識={'需驗證' if bio else '正常'}",
            f"• 挖礦：批次 {safe_int(ms.get('batches'), 0)}｜挖 {safe_int(ms.get('mined'), 0)} / 完 {safe_int(ms.get('completed'), 0)} / 敗 {safe_int(ms.get('failed'), 0)}",
            f"• Pending：{safe_int(bp.get('pending_count'), 0)}（可送 {safe_int(bp.get('viable_pending_count'), 0)}）｜{quota_line}",
            f"• 金字塔：平台 {par.get('platform_pyramid_filled', 0)}/{par.get('platform_pyramid_total', 211)}｜藍圖 {par.get('blueprint_pyramid_filled', 0)}/{par.get('blueprint_pyramid_total', 31)}",
            f"• Osmosis：計畫達標 {par.get('osmosis_plan_eligible_scopes', 0)} 區（平台 {par.get('osmosis_platform_eligible_scopes', 0)} 區）｜EUR_D1 缺 IC {par.get('osmosis_eur_d1_gap_ic_clean', 0)}",
            f"• Crypto：Cycle {safe_int(hb.get('cycle'), 0)}｜{reg}｜權益 {safe_float(hb.get('total_equity_usdt'), 0.0):.2f} USDT｜延遲 {safe_float(hb.get('cycle_latency_ms'), 0.0):.0f}ms",
            f"• 對帳：gap={safe_float(rec.get('reconciliation_gap_usdt'), 0.0):.4f}｜pf_mis={safe_int(rec.get('partial_fill_qty_mismatches'), 0)}",
        ]
    )


def format_unified_health_summary(
    *,
    repo_root: Path | None = None,
    state_dir: Path | None = None,
) -> str:
    store = LineStateStore(state_dir=state_dir, repo_root=repo_root)
    tel = load_unified_telemetry(repo_root=repo_root, state_dir=state_dir)
    auth = tel.get("auth_state") or {}
    hb = tel.get("crypto_hb") or {}
    bp = tel.get("brain_pending") or {}
    used = store.get_monthly_push_used()
    q_ex = store.is_push_quota_exhausted_cached()
    applied_n = len(store.list_applied_patches())
    now_iso = datetime.now(timezone.utc).isoformat()
    return "\n".join(
        [
            f"🩺 服務體檢 ({tel.get('generated_at_taipei', '')})",
            f"• BRAIN Auth：biometrics_required={bool(auth.get('biometrics_required', False))}",
            f"• BRAIN Pending 檔：viable={safe_int(bp.get('viable_pending_count'), 0)} / total={safe_int(bp.get('pending_count'), 0)}",
            f"• Crypto Testnet：PID={safe_int(hb.get('pid'), 0)} Cycle={safe_int(hb.get('cycle'), 0)} lat={safe_float(hb.get('cycle_latency_ms'), 0.0):.0f}ms",
            f"• LINE Push：本月已用 {used}｜429 鎖定={'是' if q_ex else '否'}｜已套用補包紀錄={applied_n}",
            f"• UTC：{now_iso[:19]}Z",
        ]
    )
