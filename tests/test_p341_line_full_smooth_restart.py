from __future__ import annotations

import os

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications import line_bot_handler as lbh


def test_p341_schedule_detached_full_restart_spawns_watchdog_and_targets_webhook(tmp_path: Path, monkeypatch) -> None:
    spawned: list[dict] = []

    def _fake_popen(cmd, **kwargs):
        spawned.append({"cmd": list(cmd), "kwargs": dict(kwargs)})
        return object()

    monkeypatch.setattr(lbh.subprocess, "Popen", _fake_popen)

    ok = lbh.schedule_detached_full_restart(tmp_path, include_crypto=False, _os_name="nt")
    assert ok is True
    assert len(spawned) == 1
    ps_cmd = spawned[0]["cmd"][-1]
    assert "headless_brain_miner" in ps_cmd
    assert "line_webhook_server" in ps_cmd
    assert "headless_crypto_bot" not in ps_cmd
    assert "watchdog_check.ps1" in ps_cmd
    assert spawned[0]["kwargs"].get("creationflags") == (0x00000008 | 0x00000200)


def test_p341_line_smooth_restart_command_triggers_detached_full_restart(tmp_path: Path, monkeypatch) -> None:
    calls: list[bool] = []
    replies: list[str] = []

    monkeypatch.setattr(lbh, "schedule_detached_full_restart", lambda root, include_crypto=False: calls.append(bool(include_crypto)) or True)
    res = lbh.handle_line_text_command(
        "平滑重啟",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="tok-1",
        state_dir=tmp_path,
        root=tmp_path,
        replier=lambda tok, msgs: replies.extend(msgs) or {"ok": True},
        pusher=lambda msgs: {"ok": True},
    )
    assert res["ok"] is True
    assert res["action"] == "RESTART"
    assert calls == [False]
    assert replies and "LINE Webhook" in replies[0]

    calls.clear()
    replies.clear()
    res_all = lbh.handle_line_text_command(
        "全套重啟",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="tok-2",
        state_dir=tmp_path,
        root=tmp_path,
        replier=lambda tok, msgs: replies.extend(msgs) or {"ok": True},
        pusher=lambda msgs: {"ok": True},
    )
    assert res_all["ok"] is True
    assert calls == [True]
    assert replies and "CryptoBot" in replies[0]
