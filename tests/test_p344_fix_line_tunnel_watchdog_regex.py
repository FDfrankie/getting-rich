from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _extract_tunnel_regex(ps1_text: str) -> str:
    marker = "$tunnelProcs = @(Get-CimInstance"
    for line in ps1_text.splitlines():
        if marker in line:
            m = re.search(r"-match\s+'([^']*(?:''[^']*)*)'", line)
            assert m is not None, f"Could not extract -match regex from: {line}"
            return m.group(1).replace("''", "'")
    raise AssertionError("Could not find $tunnelProcs line in watchdog_check.ps1")


def test_watchdog_tunnel_regex_matches_quoted_and_unquoted_cmdlines() -> None:
    ps1 = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    pattern = _extract_tunnel_regex(ps1)
    rx = re.compile(pattern, re.IGNORECASE)

    quoted_double = (
        r'"C:\Users\mis\miniconda3\python.exe" -B -u '
        r'"G:\我的雲端硬碟\炒幣\scripts\line_ops_cli.py" tunnel'
    )
    quoted_single = (
        r"python.exe -B -u 'G:\我的雲端硬碟\炒幣\scripts\line_ops_cli.py' tunnel"
    )
    unquoted = r"python.exe -B -u scripts/line_ops_cli.py tunnel"
    biometrics = (
        r'"C:\Users\mis\miniconda3\python.exe" -B '
        r'"G:\我的雲端硬碟\炒幣\scripts\line_ops_cli.py" biometrics --check'
    )

    assert rx.search(quoted_double) is not None
    assert rx.search(quoted_single) is not None
    assert rx.search(unquoted) is not None
    assert rx.search(biometrics) is None


def test_line_ops_cli_backoff_capped_below_watchdog_grace() -> None:
    src = (ROOT / "scripts" / "line_ops_cli.py").read_text(encoding="utf-8")
    assert "backoff = min(15.0, backoff * 2.0)" in src
    assert "backoff = min(60.0, backoff * 2.0)" not in src


def test_extract_tunnel_url_supports_cloudflared_and_pinggy() -> None:
    from scripts.line_ops_cli import _check_public_dns_ready, extract_tunnel_url

    assert (
        extract_tunnel_url("INF https://foo-bar-baz.trycloudflare.com ok", "cloudflared")
        == "https://foo-bar-baz.trycloudflare.com"
    )
    assert (
        extract_tunnel_url("URL: https://abc-1-2-3.free.pinggy.net", "pinggy")
        == "https://abc-1-2-3.free.pinggy.net"
    )
    assert (
        extract_tunnel_url("URL: https://xyz.run.pinggy-free.link", "pinggy")
        == "https://xyz.run.pinggy-free.link"
    )
    assert _check_public_dns_ready("https://abc.free.pinggy.net") is True
    src = (ROOT / "scripts" / "line_ops_cli.py").read_text(encoding="utf-8")
    assert "saw_cf_429" in src
    assert 'provider_state["provider"] = "pinggy"' in src
