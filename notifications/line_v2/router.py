from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommandRoute:
    name: str
    triggers: tuple[str, ...]
    handler_key: str
    description: str


DEFAULT_COMMAND_ROUTES: tuple[CommandRoute, ...] = (
    CommandRoute("persona", ("persona", "persona 驗證", "驗證", "刷臉", "biometrics"), "persona_verify", "BRAIN Persona biometrics verification"),
    CommandRoute("apply_all", ("套用全部補包並重啟", "套用全部補包", "apply all", "全部套用"), "apply_all_patches", "Apply all staging patches transactionally"),
    CommandRoute("apply_latest", ("套用最新補包", "套用補包", "apply patch", "套用"), "apply_latest_patch", "Apply latest staging patch transactionally"),
    CommandRoute("restart", ("平滑重啟", "重啟", "restart"), "smooth_restart", "Trigger smooth service restart"),
    CommandRoute("tasks", ("任務清單", "任務", "tasks", "task"), "task_list", "List queued LINE tasks"),
    CommandRoute("notices", ("領取通知", "未讀通知", "通知", "inbox", "notices"), "claim_notices", "Claim free Reply pending notices"),
    CommandRoute("test_push", ("測試與推送", "測試推播", "test push", "push test"), "test_push", "Run test & push health check"),
    CommandRoute("ack_alert", ("告警已讀", "已讀", "ack"), "ack_alert", "Acknowledge active alerts"),
    CommandRoute("status", ("狀態", "即時狀態", "status", "report", "報表", "總覽"), "status_report", "System & PnL overview"),
    CommandRoute("profit", ("收益", "收益報表", "profit", "pnl", "獲利", "賺"), "profit_report", "BRAIN & Crypto PnL"),
    CommandRoute("brain", ("brain", "挖礦", "alpha", "礦機", "osmosis"), "brain_status", "BRAIN miner & Osmosis status"),
    CommandRoute("crypto", ("crypto", "幣", "持倉", "部位", "testnet"), "crypto_status", "Crypto positions & heartbeat"),
    CommandRoute("quota", ("配額", "quota", "submit", "提交"), "quota_status", "Daily BRAIN submission quota"),
    CommandRoute("health", ("健康", "health", "服務體檢", "體檢", "check"), "health_check", "Service & DB health check"),
    CommandRoute("help", ("help", "指令", "說明", "?"), "help_menu", "Available commands"),
)


_P668_LINE_ROUTER_HARDENING = True
_P618_LINE_V2_ROUTER_EXPANDED = True


def _normalize_command_text(text: object) -> str:
    if not isinstance(text, str):
        return ""
    norm = text.strip().replace("？", "?").lower()
    if norm.startswith(("/", "／")):
        norm = norm[1:].strip()
    return norm


def _is_ascii_word(token: str) -> bool:
    return bool(token) and token.isascii() and all(ch.isalnum() or ch == "_" for ch in token)


def _matches_prefix(norm: str, trigger: str) -> bool:
    if not trigger or not norm.startswith(trigger):
        return False
    if len(norm) == len(trigger):
        return True
    if _is_ascii_word(trigger):
        next_ch = norm[len(trigger)]
        return not (next_ch.isascii() and (next_ch.isalnum() or next_ch == "_"))
    return True


def classify_command(text: str, routes: tuple[CommandRoute, ...] = DEFAULT_COMMAND_ROUTES) -> str | None:
    norm = _normalize_command_text(text)
    if not norm or not routes:
        return None
    normalized_routes: list[tuple[CommandRoute, tuple[str, ...]]] = []
    for route in routes:
        triggers = tuple(
            t.strip().replace("？", "?").lower()
            for t in (route.triggers or ())
            if isinstance(t, str) and t.strip()
        )
        if triggers:
            normalized_routes.append((route, triggers))
    for route, triggers in normalized_routes:
        if norm in triggers:
            return route.handler_key
    best_handler: str | None = None
    best_len = -1
    for route, triggers in normalized_routes:
        for trig in triggers:
            if _matches_prefix(norm, trig) and len(trig) > best_len:
                best_len = len(trig)
                best_handler = route.handler_key
    return best_handler
