from __future__ import annotations

import types
from datetime import datetime, timezone
from pathlib import Path

from notifications import line_bot_handler as lbh


def test_is_process_running_checks_pythonw_and_status_fallback(monkeypatch, tmp_path: Path):
    captured_cmds = []

    def _fake_run(cmd, **kwargs):
        captured_cmds.append(" ".join(cmd))
        return types.SimpleNamespace(returncode=0, stdout="1\n", stderr="")

    monkeypatch.setattr(lbh, "os", types.SimpleNamespace(name="nt", getenv=lbh.os.getenv))
    monkeypatch.setattr(lbh.subprocess, "run", _fake_run)
    assert lbh._is_process_running("headless_brain_miner") is True
    assert "Name='pythonw.exe'" in captured_cmds[0]
    assert "Name='python.exe'" in captured_cmds[0]

    assert lbh.restart_brain_miner_runner(force_restart=True) is True
    assert any("Name='pythonw.exe'" in c for c in captured_cmds[1:])


def test_build_status_report_uses_fresh_heartbeat_fallback(monkeypatch, tmp_path: Path):
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    fresh_utc = datetime.now(timezone.utc).isoformat()
    (tmp_path / "data_persistence" / "brain_pending_status.json").write_text(
        f'{{"updated_at_utc": "{fresh_utc}", "pending_count": 93, "candidate_pool_counts": {{"SUBMITTED": 23}}, "miner_stats": {{"completed": 301, "accepted": 12}}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: False)
    report = lbh._build_status_report(tmp_path, tmp_path)
    assert ("Quant_BrainMiner：🟢 運行中" in report) or ("Miner 🟢 運行中" in report)
