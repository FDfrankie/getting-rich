"""Unit tests for P247 Zero-agy-Token LINE Bot Remote Ops & Task Queue."""
from __future__ import annotations

import json
from pathlib import Path

from notifications.line_remote_ops import (
    complete_line_task,
    enqueue_line_task,
    handle_remote_ops_command,
    resolve_whitelisted_installer,
)


def test_patch_whitelist_blocks_traversal_and_non_installers(tmp_path: Path) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    ok_file = staging / "install_p246_demo.py"
    ok_file.write_text("print('ok')\n", encoding="utf-8")
    bad_file = staging / "delete_everything.py"
    bad_file.write_text("print('no')\n", encoding="utf-8")

    p_ok, err_ok = resolve_whitelisted_installer(tmp_path, "install_p246_demo.py")
    assert err_ok == "" and p_ok == ok_file.resolve()

    p_bad, err_bad = resolve_whitelisted_installer(tmp_path, "delete_everything.py")
    assert p_bad is None and "拒絕執行" in err_bad

    p_trav, err_trav = resolve_whitelisted_installer(tmp_path, "../install_p246_demo.py")
    assert p_trav is None and "拒絕執行" in err_trav


def test_remote_ops_apply_patch_and_task_queue(tmp_path: Path) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    marker_out = tmp_path / "applied_marker.txt"
    (staging / "install_p999_smoke.py").write_text(
        "import argparse\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser(); p.add_argument('--root', default='.')\n"
        "a = p.parse_args(); (Path(a.root)/'applied_marker.txt').write_text('DONE', encoding='utf-8')\n"
        "print('SMOKE_OK')\n",
        encoding="utf-8",
    )

    replies: list[list[str]] = []
    pushes: list[str] = []
    res = handle_remote_ops_command(
        "套用最新補包",
        proj_root=tmp_path,
        reply_token="rt",
        replier=lambda _rt, msgs: replies.append(msgs),
        pusher=lambda msg: pushes.append(msg),
        async_exec=False,
    )
    assert res is not None and res["ok"] is True
    assert marker_out.read_text(encoding="utf-8") == "DONE"
    assert any("套用成功" in p for p in pushes) or any("套用成功" in m for msgs in replies for m in msgs)

    t_res = handle_remote_ops_command(
        "交辦 建立 BRAIN Lab Python Alpha 範本",
        proj_root=tmp_path,
        reply_token="rt2",
        replier=lambda _rt, msgs: replies.append(msgs),
        pusher=lambda msg: pushes.append(msg),
        async_exec=False,
    )
    assert t_res is not None and t_res["action"] == "TASK_ENQUEUED"
    assert t_res["task"]["category"] == "TUNING"
    q_data = json.loads((tmp_path / "data_persistence" / "line_task_queue.json").read_text(encoding="utf-8"))
    assert len(q_data["tasks"]) == 1

    ok_done, msg_done = complete_line_task(tmp_path, "T001")
    assert ok_done is True and "T001" in msg_done
