"""Unit tests for P248 Natural-Language OWNER_INBOX.md Capture in LINE Bot."""
from __future__ import annotations

from pathlib import Path

from notifications.line_remote_ops import capture_natural_language_inbox


def test_natural_language_captured_into_owner_inbox_md(tmp_path: Path) -> None:
    replies: list[list[str]] = []
    msg = "我已經解鎖 BRAIN Lab 了，先讓研究員調查怎麼做，需要我看官網文件就推 LINE 問我，規格確定後交給工程師實作。"
    out = capture_natural_language_inbox(
        msg,
        proj_root=tmp_path,
        reply_token="rt_demo",
        user_id="U_owner",
        replier=lambda _rt, msgs: replies.append(msgs),
    )
    assert out is not None
    assert out["action"] == "OWNER_INBOX_CAPTURED"
    assert out["task"]["id"] == "T001"
    assert "研究員" in out["task"]["roles"] and "工程師" in out["task"]["roles"]
    assert replies and "OWNER_INBOX.md" in replies[0][0]

    inbox = tmp_path / "OWNER_INBOX.md"
    assert inbox.exists()
    raw = inbox.read_bytes()
    assert b"\r\n" not in raw  # strict LF
    txt = raw.decode("utf-8")
    assert "[T001]" in txt and "BRAIN Lab" in txt


def test_short_text_not_captured_as_inbox_task(tmp_path: Path) -> None:
    out = capture_natural_language_inbox(
        "嗨",
        proj_root=tmp_path,
        reply_token="rt_short",
        replier=lambda *_a, **_k: None,
    )
    assert out is None
    assert not (tmp_path / "OWNER_INBOX.md").exists()
