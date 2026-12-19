from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_p462_watchdog_has_brain_miner_stale_heartbeat_recovery() -> None:
    ps1 = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "P462_BRAIN_MINER_STALE_HEARTBEAT_MONITOR" in ps1
    assert "brain_pending_status.json" in ps1
    assert "$brainStatusAge -gt 2700 -and $minerUptimeSec -gt 600" in ps1
    assert "-not $isDryRun" in ps1
    assert "-not $brainCooldownActive" in ps1
    assert "P462_STALE_BRAIN_MINER" in ps1
    assert 'Start-ScheduledTask -TaskName "Quant_BrainMiner"' in ps1
