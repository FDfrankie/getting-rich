"""AI-Native cross-file anti-drift governance contract checks (P107)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.generate_project_manifest import CORE_PACKAGES, build_manifest, check_manifest_bytes

BASE_DIR = Path(__file__).resolve().parent.parent

GOVERNANCE_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "GEMINI.md",
    "README.md",
    "PROJECT_MANIFEST.json",
    ".env.example",
    ".gitleaks.toml",
    "pyproject.toml",
    "requirements.txt",
    ".github/workflows/future-offline-ci.yml",
)


def test_1_governance_files_pure_lf_and_no_bom() -> None:
    """All 9 governance files must exist as UTF-8 without BOM and use pure LF line endings."""
    for rel in GOVERNANCE_FILES:
        fp = BASE_DIR / rel
        assert fp.exists(), f"Missing governance file: {rel}"
        raw = fp.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{rel} has UTF-8 BOM"
        assert b"\r" not in raw, f"{rel} contains CR/CRLF; must be pure LF"
        raw.decode("utf-8")


def test_2_project_manifest_byte_equality_and_dynamic_truth() -> None:
    """PROJECT_MANIFEST.json must match generate_project_manifest.py output byte-for-byte."""
    ok, msg = check_manifest_bytes(BASE_DIR / "PROJECT_MANIFEST.json", BASE_DIR)
    assert ok, msg
    manifest = json.loads((BASE_DIR / "PROJECT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest == build_manifest(BASE_DIR)
    assert manifest["runtime_switches"]["brain_auto_submit_default"] is False
    assert manifest["runtime_switches"]["brain_max_daily_submissions"] == 4


def test_3_three_markdowns_consistent_and_portable() -> None:
    """AGENTS.md, GEMINI.md, and README.md must stay thin, portable, and SSOT-consistent."""
    agents = (BASE_DIR / "AGENTS.md").read_text(encoding="utf-8")
    gemini = (BASE_DIR / "GEMINI.md").read_text(encoding="utf-8")
    readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")

    assert len(agents.splitlines()) <= 150
    assert len(gemini.splitlines()) <= 30
    assert len(readme.splitlines()) <= 60

    for name, txt in (("AGENTS.md", agents), ("GEMINI.md", gemini), ("README.md", readme)):
        assert "PROJECT_MANIFEST.json" in txt, f"{name} must point to PROJECT_MANIFEST.json"
        assert not re.search(r"[A-Za-z]:\\", txt), f"{name} must not hardcode local Windows drive paths"
        assert "BRAIN_AUTO_SUBMIT_ENABLED=true" not in txt or "Never enable `BRAIN_AUTO_SUBMIT_ENABLED=true`" in txt

    assert "AGENTS.md" in gemini
    assert "AGENTS.md" in readme
    assert "8 × 10" not in gemini and "8 x 10" not in gemini


def test_4_env_example_zero_secrets_and_aligned() -> None:
    """Template .env.example must define >=16 switches, enforce fail-closed defaults, and leak zero secrets."""
    raw = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
    kv: dict[str, str] = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        kv[k.strip()] = v.strip()

    assert len(kv) >= 16, f"Expected >=16 switches in .env.example, got {len(kv)}"
    assert kv.get("TRADING_MODE") == "LOCAL_PAPER"
    assert kv.get("BRAIN_AUTO_SUBMIT_ENABLED") == "false"
    assert kv.get("BRAIN_MAX_DAILY_SUBMISSIONS") == "4"
    assert kv.get("HOST") == "127.0.0.1"

    secret_keys = (
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "BINANCE_TESTNET_API_KEY",
        "BINANCE_TESTNET_API_SECRET",
        "BITUNIX_API_KEY",
        "BITUNIX_API_SECRET",
        "BRAIN_EMAIL",
        "BRAIN_PASSWORD",
        "ALERT_WEBHOOK_URL",
    )
    for sk in secret_keys:
        assert kv.get(sk, "") == "", f".env.example must keep {sk} empty"


def test_5_ci_includes_manifest_check_ruff_gitleaks_and_all_core_packages() -> None:
    """future-offline-ci.yml must enforce manifest --check, ruff, gitleaks, and cover all core packages."""
    ci = (BASE_DIR / ".github" / "workflows" / "future-offline-ci.yml").read_text(encoding="utf-8")
    assert "python -B scripts/generate_project_manifest.py --check" in ci
    assert "ruff check" in ci
    assert "gitleaks" in ci
    for pkg in CORE_PACKAGES:
        assert pkg in ci, f"CI workflow missing core package: {pkg}"


def test_6_gitleaks_config_hardened_and_packaging_aligned() -> None:
    """gitleaks must catch api_secret without blanket tests/* bypass, and pyproject/requirements stay aligned."""
    gitleaks = (BASE_DIR / ".gitleaks.toml").read_text(encoding="utf-8")
    assert "useDefault = true" in gitleaks
    assert "api[_-]?secret" in gitleaks
    assert "^tests/.*" not in gitleaks

    pyproject = (BASE_DIR / "pyproject.toml").read_text(encoding="utf-8")
    reqs = (BASE_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "quant_core*" in pyproject
    assert "schedule" in pyproject and "schedule" in reqs
    assert "ruff" in pyproject and "ruff" in reqs
    assert (BASE_DIR / ".dockerignore").exists()
    render = (BASE_DIR / "render.yaml").read_text(encoding="utf-8")
    assert '"USDT"' in render
