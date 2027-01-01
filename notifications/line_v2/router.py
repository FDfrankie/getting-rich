from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommandRoute:
    name: str
    triggers: tuple[str, ...]
    handler_key: str
    description: str


DEFAULT_COMMAND_ROUTES: tuple[CommandRoute, ...] = (
    CommandRoute("status", ("狀態", "status", "report", "報表", "總覽"), "status_report", "System & PnL overview"),
    CommandRoute("profit", ("收益", "profit", "pnl", "獲利", "賺"), "profit_report", "BRAIN & Crypto PnL"),
    CommandRoute("brain", ("brain", "挖礦", "alpha", "礦機", "osmosis"), "brain_status", "BRAIN miner & Osmosis status"),
    CommandRoute("crypto", ("crypto", "幣", "持倉", "部位", "testnet"), "crypto_status", "Crypto positions & heartbeat"),
    CommandRoute("quota", ("配額", "quota", "submit", "提交"), "quota_status", "Daily BRAIN submission quota"),
    CommandRoute("health", ("健康", "health", "體檢", "check"), "health_check", "Service & DB health check"),
    CommandRoute("help", ("help", "指令", "說明", "?"), "help_menu", "Available commands"),
)


_P668_LINE_ROUTER_HARDENING = True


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
