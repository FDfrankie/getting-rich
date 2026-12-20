#!/usr/bin/env python3
from __future__ import annotations

import os

from pathlib import Path

from notifications import line_bot_handler as lbh
from scripts import line_ops_cli


def test_rich_menu_buttons_replaced_with_account_and_elite() -> None:
    titles = [cell[3] for cell in line_ops_cli.BUTTON_CELLS]
    send_texts = [cell[5] for cell in line_ops_cli.BUTTON_CELLS]
    assert "領取通知" in titles
    assert "服務體檢" in titles
    assert "今日已提交" not in titles
    assert "Labs 橋接" not in titles
    assert "領取通知" in send_texts
    assert "服務體檢" in send_texts
    assert "測試與推送" in send_texts
    assert line_ops_cli.RICH_MENU_SPEC["name"] == "QuantOps_P369"


def test_refresh_menu_command_invokes_run_rich_menu(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    called: list[bool] = []
    monkeypatch.setattr("scripts.line_ops_cli.run_rich_menu", lambda: called.append(True) or 0)
    replies: list[list[str]] = []
    res = lbh.handle_line_text_command(
        "更新選單",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_menu",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(msgs),
    )
    assert called == [True]
    assert res["ok"] is True
    assert res["action"] == "REFRESH_MENU"
    assert replies and "已更新" in replies[0][0]
