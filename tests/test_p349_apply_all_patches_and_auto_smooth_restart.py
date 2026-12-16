from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import notifications.line_remote_ops as lro


def test_p349_resolve_all_sorts_ascending_by_patch_number(tmp_path: Path) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    (staging / "install_p348_b.py").write_text("print('348')", encoding="utf-8")
    (staging / "install_p346_a.py").write_text("print('346')", encoding="utf-8")
    (staging / "install_p347_c.py").write_text("print('347')", encoding="utf-8")
    (staging / "obsolete_p346.bak").write_text("ignore", encoding="utf-8")

    targets = lro.resolve_all_whitelisted_installers(tmp_path)
    assert [p.name for p in targets] == [
        "install_p346_a.py",
        "install_p347_c.py",
        "install_p348_b.py",
    ]


def test_p349_apply_all_runs_all_installers_and_auto_restarts(tmp_path: Path, monkeypatch) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    (staging / "install_p346_first.py").write_text("print('ok')", encoding="utf-8")
    (staging / "install_p348_second.py").write_text("print('ok')", encoding="utf-8")

    executed: list[str] = []
    restarted: list[tuple[Path, bool]] = []
    pushed: list[str] = []
    replied: list[list[str]] = []

    def _fake_run(proj_root: Path, target_path: Path) -> dict:
        executed.append(target_path.name)
        return {"ok": True, "name": target_path.name, "test_summary": "2 passed", "deleted_after_apply": True}

    def _fake_restart(proj_root: Path, *, include_crypto: bool = True) -> bool:
        restarted.append((proj_root, include_crypto))
        return True

    monkeypatch.setattr(lro, "run_whitelisted_installer", _fake_run)
    monkeypatch.setattr(lro, "_trigger_auto_smooth_restart", _fake_restart)

    out = lro.handle_remote_ops_command(
        "套用最新補包",
        proj_root=tmp_path,
        reply_token="tok",
        replier=lambda tok, msgs: replied.append(msgs),
        pusher=lambda msg: pushed.append(msg),
        async_exec=False,
    )
    assert out is not None and out["ok"] is True
    assert executed == ["install_p346_first.py", "install_p348_second.py"]
    assert restarted == [(tmp_path, True)]
    assert any("全套平滑重啟" in m for m in (pushed + [x for b in replied for x in b]))


def test_p349_no_restart_when_all_patches_fail(tmp_path: Path, monkeypatch) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    (staging / "install_p349_bad.py").write_text("raise RuntimeError('boom')", encoding="utf-8")

    restarted: list[bool] = []
    monkeypatch.setattr(
        lro,
        "run_whitelisted_installer",
        lambda proj_root, target_path: {"ok": False, "name": target_path.name, "error": "boom"},
    )
    monkeypatch.setattr(lro, "_trigger_auto_smooth_restart", lambda *a, **kw: restarted.append(True) or True)

    out = lro.handle_remote_ops_command(
        "套用所有補包",
        proj_root=tmp_path,
        reply_token="tok",
        replier=lambda tok, msgs: None,
        pusher=lambda msg: None,
        async_exec=False,
    )
    assert out is not None and out["ok"] is False
    assert restarted == []


def test_p349_rich_menu_button_updated() -> None:
    cli_src = (ROOT / "scripts" / "line_ops_cli.py").read_text(encoding="utf-8")
    assert '"套用全部補包並重啟", "Apply All + Restart", "套用全部補包並重啟"' in cli_src
