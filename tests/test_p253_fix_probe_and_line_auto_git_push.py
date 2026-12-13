"""Unit tests for P253 LINE auto git push."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_p253_auto_git_commit_and_push_with_local_bare_remote(tmp_path: Path) -> None:
    lro = PROJECT_ROOT / "notifications" / "line_remote_ops.py"
    if not lro.exists():
        return
    from notifications.line_remote_ops import auto_git_commit_and_push

    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(work)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(work), check=True)
    subprocess.run(["git", "config", "user.name", "Test Bot"], cwd=str(work), check=True)
    (work / ".gitignore").write_text(".env\n*.db\n_staging/*\n", encoding="utf-8", newline="\n")
    (work / "README.md").write_text("init\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", "-A"], cwd=str(work), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(work), check=True)
    subprocess.run(["git", "push", "-u", "origin", "HEAD"], cwd=str(work), check=True, capture_output=True)

    # Create a normal change + a secret .env that must NOT be pushed
    (work / "hello.txt").write_text("p253\n", encoding="utf-8", newline="\n")
    (work / ".env").write_text("SECRET=123\n", encoding="utf-8", newline="\n")

    res = auto_git_commit_and_push(work, "install_p253_demo.py")
    assert res["ok"] is True
    assert res.get("pushed") is True
    ls_files = subprocess.run(["git", "ls-files"], cwd=str(work), capture_output=True, text=True, check=True).stdout
    assert "hello.txt" in ls_files
    assert ".env" not in ls_files
