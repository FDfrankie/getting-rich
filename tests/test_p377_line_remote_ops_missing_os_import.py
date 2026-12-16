from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from unittest.mock import patch


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("line_remote_ops_p377", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p377_line_remote_ops_imports_os() -> None:
    target = Path(__file__).resolve().parents[1] / "notifications" / "line_remote_ops.py"
    src = target.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(target))
    has_os = any(
        isinstance(node, ast.Import) and any(alias.name == "os" for alias in node.names)
        for node in tree.body
    )
    assert has_os, "notifications/line_remote_ops.py must import os at module level"


def test_p377_handle_remote_ops_apply_does_not_raise_name_error(tmp_path: Path) -> None:
    target = Path(__file__).resolve().parents[1] / "notifications" / "line_remote_ops.py"
    mod = _load_module(target)
    staging = tmp_path / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    dummy = staging / "install_p999_dummy.py"
    dummy.write_text("print('ok')\n", encoding="utf-8")

    replies: list[list[str]] = []
    pushes: list[str] = []

    def fake_replier(reply_token: str, messages: list[str]) -> bool:
        replies.append(list(messages))
        return True

    def fake_pusher(text: str) -> bool:
        pushes.append(text)
        return True

    def fake_run(proj_root: Path, patch_path: Path) -> dict:
        return {
            "ok": True,
            "name": patch_path.name,
            "returncode": 0,
            "test_summary": "1 passed",
            "deleted_after_apply": False,
        }

    with patch.object(mod, "run_whitelisted_installer", side_effect=fake_run), patch.object(
        mod, "_trigger_auto_smooth_restart", return_value=False
    ), patch.object(
        mod, "auto_git_commit_and_push", return_value={"status": "skipped"}
    ):
        res = mod.handle_remote_ops_command(
            "套用全部補包",
            proj_root=tmp_path,
            reply_token="tok_p377",
            replier=fake_replier,
            pusher=fake_pusher,
            async_exec=False,
        )

    assert isinstance(res, dict)
    assert replies or pushes
