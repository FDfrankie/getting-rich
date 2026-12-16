from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import notifications.line_remote_ops as lro


def test_p354_apply_patch_uses_free_reply_token_not_push(tmp_path: Path, monkeypatch) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    (staging / "install_p354_demo.py").write_text("print('ok')", encoding="utf-8")

    replied: list[list[str]] = []
    pushed: list[str] = []
    restarted: list[bool] = []

    monkeypatch.setattr(
        lro,
        "run_whitelisted_installer",
        lambda root, target: {"ok": True, "name": target.name, "test_summary": "3 passed", "deleted_after_apply": True},
    )
    monkeypatch.setattr(lro, "_trigger_auto_smooth_restart", lambda root, include_crypto=True: restarted.append(True) or True)

    out = lro.handle_remote_ops_command(
        "套用所有補包",
        proj_root=tmp_path,
        reply_token="free_tok_123",
        replier=lambda tok, msgs: replied.append(msgs) or {"ok": True},
        pusher=lambda msg: pushed.append(msg) or {"ok": True},
        async_exec=False,
    )
    assert out is not None and out["ok"] is True
    assert out["result"]["delivery_mode"] == "reply"
    assert len(replied) == 1
    assert "補包套用成功" in replied[0][0]
    assert pushed == []
    assert restarted == [True]


def test_p354_reply_failure_falls_back_to_push(tmp_path: Path, monkeypatch) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir()
    (staging / "install_p354_fallback.py").write_text("print('ok')", encoding="utf-8")

    pushed: list[str] = []

    monkeypatch.setattr(
        lro,
        "run_whitelisted_installer",
        lambda root, target: {"ok": True, "name": target.name, "test_summary": "1 passed", "deleted_after_apply": True},
    )
    monkeypatch.setattr(lro, "_trigger_auto_smooth_restart", lambda root, include_crypto=True: True)

    out = lro.handle_remote_ops_command(
        "套用所有補包",
        proj_root=tmp_path,
        reply_token="expired_tok",
        replier=lambda tok, msgs: {"ok": False, "status_code": 400, "error": "Invalid reply token"},
        pusher=lambda msg: pushed.append(msg) or {"ok": True},
        async_exec=False,
    )
    assert out is not None and out["ok"] is True
    assert out["result"]["delivery_mode"] == "push"
    assert len(pushed) == 1
    assert "補包套用成功" in pushed[0]


def test_p354_run_tests_uses_free_reply_token(tmp_path: Path, monkeypatch) -> None:
    replied: list[list[str]] = []
    pushed: list[str] = []

    class _FakeProc:
        returncode = 0
        stdout = "5 passed in 1.2s"
        stderr = ""

    monkeypatch.setattr(lro.subprocess, "run", lambda *a, **kw: _FakeProc())

    out = lro.handle_remote_ops_command(
        "跑測試",
        proj_root=tmp_path,
        reply_token="free_test_tok",
        replier=lambda tok, msgs: replied.append(msgs) or {"ok": True},
        pusher=lambda msg: pushed.append(msg) or {"ok": True},
        async_exec=False,
    )
    assert out is not None and out["ok"] is True
    assert out["result"]["delivery_mode"] == "reply"
    assert len(replied) == 1 and "5 passed" in replied[0][0]
    assert pushed == []
