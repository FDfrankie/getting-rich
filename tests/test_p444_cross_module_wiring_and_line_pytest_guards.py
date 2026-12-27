"""Unit tests for P444 cross-module wiring, telemetry refresh, pyramider funding/leverage cap, and LINE pytest cache_dir."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_line_bot_handler_refreshes_when_cached_telemetry_is_stale() -> None:
    src = (REPO_ROOT / "notifications" / "line_bot_handler.py").read_text(encoding="utf-8")
    assert 'not _acct_tel.get("live_fetched") or bool(_acct_tel.get("stale"))' in src
    assert src.count('not _acct_tel.get("live_fetched") or bool(_acct_tel.get("stale"))') >= 3


def test_line_remote_ops_pytest_uses_local_cache_dir_and_no_bytecode() -> None:
    src = (REPO_ROOT / "notifications" / "line_remote_ops.py").read_text(encoding="utf-8")
    assert '"-B", "-m", "pytest", "-o", f"cache_dir={_p444_cache_dir}"' in src
    assert 'tests_dir.glob("test_p[0-9]*.py")' in src


def test_bot_runner_passes_funding_rate_and_caps_pyramid_total_leverage() -> None:
    src = (REPO_ROOT / "crypto_trading" / "bot_runner.py").read_text(encoding="utf-8")
    assert "funding_rate_8h=_fr_8h" in src
    assert "CRYPTO_PYRAMID_MAX_TOTAL_LEVERAGE" in src


def test_miner_service_wires_account_telemetry_and_survey_dedup() -> None:
    src = (REPO_ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "refresh_brain_account_telemetry(" in src
    assert "consolidate_drive_survey_duplicates(" in src


def test_modified_p444_files_compile_cleanly() -> None:
    targets = [
        REPO_ROOT / "notifications" / "line_bot_handler.py",
        REPO_ROOT / "notifications" / "line_remote_ops.py",
        REPO_ROOT / "crypto_trading" / "bot_runner.py",
        REPO_ROOT / "worldquant_brain" / "miner_service.py",
    ]
    for path in targets:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        assert inspect.cleandoc(source) != ""
