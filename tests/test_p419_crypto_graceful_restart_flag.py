from __future__ import annotations

import json
import time
from pathlib import Path

from notifications import line_bot_handler


def _load_restart_flag_fn():
    import ast
    src = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_should_consume_crypto_restart_flag"
    )
    ns = {"Path": Path, "json": json}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<p419>", "exec"), ns)
    return ns["_should_consume_crypto_restart_flag"]


def test_should_consume_crypto_restart_flag_triggers_only_when_newer(tmp_path: Path) -> None:
    consume_fn = _load_restart_flag_fn()
    flag = tmp_path / "crypto_restart_request.flag"
    now_ts = time.time()

    flag.write_text(json.dumps({"requested_at_epoch": now_ts - 60.0}), encoding="utf-8")
    assert consume_fn(now_ts + 10.0, [flag]) is False
    assert not flag.exists()

    flag.write_text(json.dumps({"requested_at_epoch": now_ts + 5.0}), encoding="utf-8")
    assert consume_fn(now_ts, [flag]) is True
    assert not flag.exists()


def test_schedule_detached_full_restart_writes_crypto_flag(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    monkeypatch.setattr(line_bot_handler, "resolve_local_state_dir", lambda: state_dir)

    called = {}

    def _fake_popen(cmd, **kwargs):
        called["cmd"] = cmd
        return object()

    monkeypatch.setattr(line_bot_handler.subprocess, "Popen", _fake_popen)
    ok = line_bot_handler.schedule_detached_full_restart(tmp_path, include_crypto=True, _os_name="nt")
    assert ok is True
    assert "cmd" in called
    f1 = state_dir / "crypto_restart_request.flag"
    f2 = tmp_path / "data_persistence" / "crypto_restart_request.flag"
    assert f1.exists()
    assert f2.exists()
    data = json.loads(f1.read_text(encoding="utf-8"))
    assert data["source"] == "schedule_detached_full_restart"
    assert float(data["requested_at_epoch"]) > 0.0
