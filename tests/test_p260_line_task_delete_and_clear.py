"""P260 tests: LINE task delete & clear commands + OWNER_INBOX.md sync."""
from __future__ import annotations

import json
from pathlib import Path

from notifications.line_remote_ops import (
    append_to_owner_inbox,
    enqueue_line_task,
    handle_remote_ops_command,
)


def test_delete_single_and_clear_all_tasks(tmp_path: Path) -> None:
    t1 = enqueue_line_task(tmp_path, "第一筆測試任務內容")
    append_to_owner_inbox(tmp_path, t1, "第一筆測試任務內容")
    t2 = enqueue_line_task(tmp_path, "第二筆測試任務內容")
    append_to_owner_inbox(tmp_path, t2, "第二筆測試任務內容")

    replied: list[str] = []
    res_del = handle_remote_ops_command(
        f"刪除任務 {t1['id']}",
        proj_root=tmp_path,
        reply_token="tok1",
        replier=lambda _t, msgs: replied.extend(msgs),
        pusher=lambda *_a, **_kw: None,
    )
    assert res_del is not None and res_del["ok"] is True and res_del["action"] == "DELETE_TASK"
    inbox_after_del = (tmp_path / "OWNER_INBOX.md").read_text(encoding="utf-8")
    assert t1["id"] not in inbox_after_del
    assert t2["id"] in inbox_after_del

    res_clr = handle_remote_ops_command(
        "清空任務",
        proj_root=tmp_path,
        reply_token="tok2",
        replier=lambda _t, msgs: replied.extend(msgs),
        pusher=lambda *_a, **_kw: None,
    )
    assert res_clr is not None and res_clr["ok"] is True and res_clr["action"] == "CLEAR_TASKS"
    q_data = json.loads((tmp_path / "data_persistence" / "line_task_queue.json").read_text(encoding="utf-8"))
    assert q_data["tasks"] == []
    inbox_after_clr = (tmp_path / "OWNER_INBOX.md").read_text(encoding="utf-8")
    assert "PENDING" not in inbox_after_clr or "## [" not in inbox_after_clr
