from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_persistence.state_paths as sp


def test_p619_resolve_canonical_system_state_db_prefers_local_state_dir_over_repo_copy(tmp_path: Path, monkeypatch) -> None:
    repo_dp = tmp_path / "repo" / "data_persistence"
    local_state = tmp_path / "quant_envs" / "state"
    repo_dp.mkdir(parents=True, exist_ok=True)
    local_state.mkdir(parents=True, exist_ok=True)
    repo_db = repo_dp / "system_state.db"
    local_db = local_state / "system_state.db"
    repo_db.write_bytes(b"repo_stale")
    local_db.write_bytes(b"local_canonical")

    monkeypatch.setenv("STATE_DB_PATH", str(repo_db))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sp.os, "name", "nt", raising=False)

    out = sp.resolve_canonical_system_state_db(repo_db, local_state_dir=local_state)
    assert out.resolve() == local_db.resolve()


def test_p619_resolve_canonical_system_state_db_respects_explicit_non_legacy_env(tmp_path: Path, monkeypatch) -> None:
    repo_dp = tmp_path / "repo" / "data_persistence"
    custom_dir = tmp_path / "custom"
    local_state = tmp_path / "quant_envs" / "state"
    repo_dp.mkdir(parents=True, exist_ok=True)
    custom_dir.mkdir(parents=True, exist_ok=True)
    local_state.mkdir(parents=True, exist_ok=True)
    repo_db = repo_dp / "system_state.db"
    custom_db = custom_dir / "custom_state.db"
    local_db = local_state / "system_state.db"
    custom_db.write_bytes(b"custom")
    local_db.write_bytes(b"local")

    monkeypatch.setenv("STATE_DB_PATH", str(custom_db))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sp.os, "name", "nt", raising=False)

    out = sp.resolve_canonical_system_state_db(repo_db, local_state_dir=local_state)
    assert out.resolve() == custom_db.resolve()


def test_p619_gdrive_sync_and_tca_default_to_canonical_ssot() -> None:
    import data_persistence.gdrive_sync as gs
    import observability.crypto_tca_engine as tca

    assert hasattr(gs, "_resolve_canonical_system_state_db")
    assert tca.resolve_canonical_system_state_db is sp.resolve_canonical_system_state_db

