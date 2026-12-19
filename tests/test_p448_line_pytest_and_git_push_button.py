from __future__ import annotations

from pathlib import Path
import subprocess

from notifications import line_remote_ops
from scripts import line_ops_cli


def test_rich_menu_bottom_right_button_is_pytest_and_push() -> None:
    cell_2_2 = [c for c in line_ops_cli.BUTTON_CELLS if c[0] == 2 and c[1] == 2]
    assert len(cell_2_2) == 1
    assert cell_2_2[0][3] == "測試與推送"
    assert cell_2_2[0][5] == "測試與推送"


def test_pytest_and_git_push_runs_git_only_when_pytest_passes(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_p448_dummy.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    replies: list[list[str]] = []
    git_calls: list[str] = []

    def _fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="1 passed in 0.10s\n", stderr="")

    def _fake_git_push(proj_root: Path, patch_name: str, *, timeout_sec: int = 60):
        git_calls.append(patch_name)
        return {"ok": True, "summary": "pushed abc1234"}

    monkeypatch.setattr(line_remote_ops.subprocess, "run", _fake_run)
    monkeypatch.setattr(line_remote_ops, "auto_git_commit_and_push", _fake_git_push)

    out = line_remote_ops.handle_remote_ops_command(
        "測試與推送",
        proj_root=tmp_path,
        reply_token="tok-1",
        user_id="U1",
        replier=lambda _t, msgs: replies.append(msgs),
        pusher=None,
        async_exec=False,
    )
    assert out is not None
    assert out["ok"] is True
    assert out["action"] == "PYTEST_AND_PUSH_DONE"
    assert git_calls == ["line_pytest_push"]
    assert replies and "pushed abc1234" in replies[0][0]


def test_legacy_elite_list_triggers_pytest_and_aborts_push_on_failure(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "tests").mkdir()
    replies: list[list[str]] = []
    git_calls: list[str] = []

    def _fake_fail(args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=1, stdout="1 failed\n", stderr="")

    def _fake_git_push(proj_root: Path, patch_name: str, *, timeout_sec: int = 60):
        git_calls.append(patch_name)
        return {"ok": True, "summary": "should not run"}

    monkeypatch.setattr(line_remote_ops.subprocess, "run", _fake_fail)
    monkeypatch.setattr(line_remote_ops, "auto_git_commit_and_push", _fake_git_push)

    out = line_remote_ops.handle_remote_ops_command(
        "菁英列表",
        proj_root=tmp_path,
        reply_token="tok-2",
        user_id="U1",
        replier=lambda _t, msgs: replies.append(msgs),
        pusher=None,
        async_exec=False,
    )
    assert out is not None
    assert out["ok"] is False
    assert git_calls == []
    assert replies and "已中止 git push" in replies[0][0]
