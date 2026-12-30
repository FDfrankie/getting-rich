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


def classify_command(text: str, routes: tuple[CommandRoute, ...] = DEFAULT_COMMAND_ROUTES) -> str | None:
    norm = str(text or "").strip().lower()
    if not norm:
        return None
    for route in routes:
        if norm in route.triggers:
            return route.handler_key
    for route in routes:
        if any(norm.startswith(t) for t in route.triggers):
            return route.handler_key
    return None
