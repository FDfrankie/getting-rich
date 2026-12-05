"""AI-Native governance contract checks (P102)."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def test_agents_md_is_present_and_thin() -> None:
    agents = BASE_DIR / "AGENTS.md"
    assert agents.exists(), "AGENTS.md must exist at repo root"
    lines = agents.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 150, f"AGENTS.md must stay thin (<=150 lines), got {len(lines)}"


def test_security_and_packaging_hygiene() -> None:
    gitleaks = (BASE_DIR / ".gitleaks.toml").read_text(encoding="utf-8")
    assert "useDefault = true" in gitleaks
    pyproject = (BASE_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert "quant_core*" in pyproject
    assert (BASE_DIR / ".dockerignore").exists()
    render = (BASE_DIR / "render.yaml").read_text(encoding="utf-8")
    assert '"USDT"' in render
