from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from notifications import line_remote_ops as ops


def test_resolve_installer_root_flag(tmp_path: Path) -> None:
    p_repo = tmp_path / "install_p901_repo.py"
    p_repo.write_text('parser.add_argument("--repo-root", default=".")\n', encoding="utf-8")
    assert ops._resolve_installer_root_flag(p_repo) == "--repo-root"

    p_root = tmp_path / "install_p902_root.py"
    p_root.write_text('parser.add_argument("--root", default=".")\n', encoding="utf-8")
    assert ops._resolve_installer_root_flag(p_root) == "--root"

    p_both = tmp_path / "install_p903_both.py"
    p_both.write_text('parser.add_argument("--root", "--repo-root", default=".")\n', encoding="utf-8")
    assert ops._resolve_installer_root_flag(p_both) == "--root"


def test_run_whitelisted_installer_fallback_chain(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ops, "auto_git_commit_and_push", lambda root, name: {"ok": True, "skipped": True})
    staging = tmp_path / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)

    p_repo = staging / "install_p991_repo_only.py"
    p_repo.write_text('parser.add_argument("--repo-root")\n', encoding="utf-8")
    calls_repo: list[list[str]] = []

    def fake_run_repo(cmd, **kwargs):
        calls_repo.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(ops.subprocess, "run", fake_run_repo)
    res_repo = ops.run_whitelisted_installer(tmp_path, p_repo)
    assert res_repo["ok"] is True
    assert len(calls_repo) == 1
    assert "--repo-root" in calls_repo[0]
    assert not p_repo.exists()

    p_noflag = staging / "install_p992_no_flag.py"
    p_noflag.write_text("print('hi')\n", encoding="utf-8")
    calls_nf: list[list[str]] = []

    def fake_run_nf(cmd, **kwargs):
        calls_nf.append(list(cmd))
        if len(cmd) > 2:
            return SimpleNamespace(returncode=2, stdout="", stderr="error: unrecognized arguments: " + cmd[2])
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(ops.subprocess, "run", fake_run_nf)
    res_nf = ops.run_whitelisted_installer(tmp_path, p_noflag)
    assert res_nf["ok"] is True
    assert len(calls_nf) == 4
    assert len(calls_nf[3]) == 2
    assert not p_noflag.exists()
