"""AI-Native multi-agent governance contract checks (seals G1-G6 & manifest drift)."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_project_manifest import MANIFEST_PATH, build_manifest, render_manifest_bytes

BASE_DIR = Path(__file__).resolve().parent.parent

REQUIRED_ENV_EXAMPLE_KEYS = {
    "TRADING_MODE", "DEFAULT_SETTLEMENT_CURRENCY", "HOST", "PORT",
    "QUANT_SECRETS_ENV_PATH", "QUANT_LOCAL_STATE_DIR",
    "BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET",
    "BITUNIX_API_KEY", "BITUNIX_API_SECRET",
    "BRAIN_EMAIL", "BRAIN_PASSWORD",
    "BRAIN_SIMULATION_ENABLED", "BRAIN_AUTO_SUBMIT_ENABLED",
    "BRAIN_CONSULTANT_MODE", "BRAIN_ENABLE_MULTI_REGION",
    "BRAIN_REGIONS", "BRAIN_MAX_DAILY_SUBMISSIONS",
    "BRAIN_MAX_CONCURRENT_SIMS", "BRAIN_MULTI_SIM_WORKERS",
    "BRAIN_MULTI_SIM_BATCH_SIZE", "BRAIN_SUBMIT_ORDER",
    "BRAIN_API_MIN_SPACING_SEC", "BRAIN_MAX_DAILY_SIGNINS",
    "BRAIN_MIN_SIGNIN_GAP_SEC", "BRAIN_DISABLE_WEB_UI_MINER",
}


def test_project_manifest_byte_exact_lf_and_bom_free() -> None:
    assert MANIFEST_PATH.exists(), "PROJECT_MANIFEST.json must exist"
    raw = MANIFEST_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "PROJECT_MANIFEST.json must be BOM-free UTF-8"
    assert b"\r" not in raw, "PROJECT_MANIFEST.json must use LF-only line endings"
    assert raw == render_manifest_bytes(BASE_DIR), "PROJECT_MANIFEST.json drifted; run generate_project_manifest.py"
    data = json.loads(raw.decode("utf-8"))
    assert data["runtime_switches"]["brain_auto_submit_default"] in (False, "respect_env")
    assert data["package_py_counts"] == build_manifest(BASE_DIR)["package_py_counts"]


def test_env_example_parity_and_safe_defaults() -> None:
    env_ex = BASE_DIR / ".env.example"
    raw = env_ex.read_bytes()
    assert b"\r" not in raw, ".env.example must use LF-only line endings"
    kv: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        kv[k.strip()] = v.strip()
    missing = sorted(REQUIRED_ENV_EXAMPLE_KEYS - set(kv))
    assert not missing, f".env.example missing required keys: {missing}"
    assert kv["BRAIN_AUTO_SUBMIT_ENABLED"].lower() == "false"
    assert kv["HOST"] == "127.0.0.1"
    for sk in ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET", "BITUNIX_API_KEY", "BITUNIX_API_SECRET", "BRAIN_EMAIL", "BRAIN_PASSWORD"):
        assert kv.get(sk, "") == "", f".env.example must leave {sk} empty"


def test_ci_and_gitleaks_contract() -> None:
    ci = (BASE_DIR / ".github" / "workflows" / "future-offline-ci.yml").read_text(encoding="utf-8")
    assert "quant_core" in ci
    assert "scripts/generate_project_manifest.py --check" in ci
    gitleaks = (BASE_DIR / ".gitleaks.toml").read_text(encoding="utf-8")
    assert "api[_-]?secret" in gitleaks.lower()
    assert "^tests/.*" not in gitleaks
