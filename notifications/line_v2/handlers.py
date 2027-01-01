from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from notifications.line_v2.formatters import format_quota_summary
from notifications.line_v2.reports import (
    format_unified_health_summary,
    format_unified_status_summary,
    load_unified_telemetry,
    safe_int,
)
from notifications.line_v2.router import DEFAULT_COMMAND_ROUTES, classify_command
from notifications.line_v2.staging_patch_engine import scan_dual_staging
from notifications.line_v2.state_store import LineStateStore
from notifications.line_v2.transport import pop_pending_notices

_P618_LINE_V2_HANDLERS = True


def build_help_menu() -> str:
    lines = ["📖 Antigravity Quant LINE v2 指令清單："]
    for route in DEFAULT_COMMAND_ROUTES:
        lines.append(f"• {route.triggers[0]} — {route.description}")
    return "\n".join(lines)


def dispatch_v2_command(
    text: str,
    *,
    repo_root: Path | None = None,
    state_dir: Path | None = None,
    handlers_override: dict[str, Callable[[str], str]] | None = None,
) -> dict[str, Any]:
    route_key = classify_command(text)
    if route_key is None:
        return {"handled": False, "route_key": None, "reply": ""}
    if handlers_override and route_key in handlers_override:
        return {"handled": True, "route_key": route_key, "reply": handlers_override[route_key](text)}

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    if route_key in ("status_report", "brain_status", "crypto_status", "profit_report"):
        tel = load_unified_telemetry(repo_root=root, state_dir=state_dir)
        return {"handled": True, "route_key": route_key, "reply": format_unified_status_summary(tel)}
    if route_key == "quota_status":
        tel = load_unified_telemetry(repo_root=root, state_dir=state_dir)
        ms = (tel.get("brain_pending") or {}).get("miner_stats") or {}
        dbg = ((ms.get("last_flush_summary") or {}).get("debug") or {})
        q_str = format_quota_summary(
            {
                "regular_count": safe_int(dbg.get("already_today"), 0),
                "power_pool_count": safe_int(dbg.get("power_pool_pure_today"), 0),
                "super_alpha_count": safe_int(dbg.get("superalpha_today"), 0),
            }
        )
        return {"handled": True, "route_key": route_key, "reply": f"📋 今日 BRAIN 配額：{q_str}"}
    if route_key == "health_check":
        return {"handled": True, "route_key": route_key, "reply": format_unified_health_summary(repo_root=root, state_dir=state_dir)}
    if route_key == "claim_notices":
        items = pop_pending_notices(state_dir, limit=10)
        if not items:
            return {"handled": True, "route_key": route_key, "reply": "✅ 目前無未讀通知。"}
        lines = [f"📬 領取 {len(items)} 則通知："]
        for it in items:
            lines.append(f"- [{it.get('category', 'general')}] {str(it.get('text') or '')[:300]}")
        return {"handled": True, "route_key": route_key, "reply": "\n".join(lines)}
    if route_key == "apply_all_patches" or route_key == "apply_latest_patch":
        pending = scan_dual_staging(root)
        return {
            "handled": True,
            "route_key": route_key,
            "reply": f"📦 雙邊 _staging 掃描到 {len(pending)} 支補包。",
        }
    if route_key == "help_menu":
        return {"handled": True, "route_key": route_key, "reply": build_help_menu()}
    if route_key == "ack_alert":
        store = LineStateStore(state_dir=state_dir, repo_root=root)
        pop_pending_notices(store.state_dir, limit=50)
        return {"handled": True, "route_key": route_key, "reply": "✅ 已標記通知與告警為已讀。"}
    return {"handled": True, "route_key": route_key, "reply": f"ℹ️ 指令已路由至 {route_key}。"}
