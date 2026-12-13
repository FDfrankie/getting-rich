"""P264 tests: Verify .agent/skills SKILL.md files exist with valid YAML frontmatter and pure LF."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def test_agent_skills_frontmatter_and_lf() -> None:
    expected = ("quant-patch-engineer", "brain-alpha-tuner")
    for name in expected:
        skill_file = BASE_DIR / ".agent" / "skills" / name / "SKILL.md"
        assert skill_file.exists(), f"Missing {skill_file}"
        raw = skill_file.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {skill_file}"
        text = raw.decode("utf-8")
        assert text.startswith(f"---\nname: {name}\ndescription: ")
        assert "\n---\n# " in text
