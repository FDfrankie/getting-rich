from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import notifications.line_bot_handler as lbh


class _FakeResp:
    status = 200
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


def test_p350_push_restart_complete_notice_reports_version_and_health(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "PATCH_REGISTRY.json").write_text(
        json.dumps({"head_applied_patch": "P350"}), encoding="utf-8"
    )
    monkeypatch.setattr(lbh.urllib.request, "urlopen", lambda req, timeout=3.0: _FakeResp())
    pushed: list[str] = []
    out = lbh.push_restart_complete_notice(
        tmp_path,
        include_crypto=True,
        pusher=lambda msg: pushed.append(msg) or {"ok": True},
        max_checks=1,
        sleep_fn=lambda s: None,
    )
    assert out["ok"] is True
    assert out["webhook_ok"] is True
    assert out["head_patch"] == "P350"
    assert len(pushed) == 1
    assert "平滑重啟完成" in pushed[0]
    assert "CryptoBot" in pushed[0]
    assert "P350" in pushed[0]


def test_p350_schedule_detached_full_restart_chains_completion_notice(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    def _fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(lbh.subprocess, "Popen", _fake_popen)
    ok = lbh.schedule_detached_full_restart(tmp_path, include_crypto=True, _os_name="nt")
    assert ok is True
    ps_cmd = captured["args"][-1]
    assert "watchdog_check.ps1" in ps_cmd
    assert "push_restart_complete_notice(r, include_crypto=True)" in ps_cmd
    assert captured["kwargs"]["cwd"] == str(tmp_path.resolve())
