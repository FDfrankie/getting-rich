from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p373_webhook_bind_retry_retries_transient_oserror(tmp_path):
    root = Path(__file__).resolve().parent.parent
    mod = _load_mod(root / "scripts" / "line_webhook_server.py", "p373_line_webhook_server")
    attempts = {"n": 0}

    class _FakeSrv:
        pass

    def _fake_factory(_addr, _handler):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise OSError("Address already in use (TIME_WAIT)")
        return _FakeSrv()

    srv = mod._bind_server_with_retry(
        "127.0.0.1",
        8788,
        server_factory=_fake_factory,
        health_probe=lambda _h, _p: False,
        max_wait_s=5.0,
        retry_interval_s=0.01,
        sleep_fn=lambda _s: None,
    )
    assert isinstance(srv, _FakeSrv)
    assert attempts["n"] == 3


def test_p373_webhook_bind_retry_exits_none_when_healthy_peer_exists():
    root = Path(__file__).resolve().parent.parent
    mod = _load_mod(root / "scripts" / "line_webhook_server.py", "p373_line_webhook_server_peer")
    attempts = {"n": 0}

    def _always_busy(_addr, _handler):
        attempts["n"] += 1
        raise OSError("Port in use by healthy server")

    srv = mod._bind_server_with_retry(
        "127.0.0.1",
        8788,
        server_factory=_always_busy,
        health_probe=lambda _h, _p: True,
        max_wait_s=5.0,
        retry_interval_s=0.01,
        sleep_fn=lambda _s: None,
    )
    assert srv is None
    assert attempts["n"] == 1


def test_p373_tunnel_fast_sync_and_reboot_bat_markers():
    root = Path(__file__).resolve().parent.parent
    cli_src = (root / "scripts" / "line_ops_cli.py").read_text(encoding="utf-8")
    assert "P373_TUNNEL_FAST_SYNC_AND_BIND_RETRY" in cli_src
    assert "_bind_tunnel_status_with_retry" in cli_src
    assert "timeout_s=45.0" in cli_src
    assert "spawn_epoch" in cli_src
    assert "Sync failed; recycling cloudflared immediately" in cli_src

    bat_path = root / "重開機的時候點我.bat"
    if bat_path.exists():
        bat_src = bat_path.read_text(encoding="utf-8")
        assert "P373_REBOOT_WAIT_WEBHOOK_HEALTH" in bat_src
        assert "127.0.0.1:8788/health" in bat_src
