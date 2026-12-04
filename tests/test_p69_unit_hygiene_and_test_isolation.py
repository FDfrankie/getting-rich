"""P69 regression tests: dimensionless small_and_stable_hump, skip univ1 Stage 1 probing, and pytest SQLite isolation."""

from __future__ import annotations

import os
import pathlib

from worldquant_brain.two_stage_funnel import STAGE1_PROBES, TwoStageAlphaFunnel


def test_small_and_stable_hump_is_dimensionless_and_safe_hump():
    probes = dict(STAGE1_PROBES)
    expr = probes["small_and_stable_hump"]
    assert "rank(" in expr
    assert "hump=0.0008" in expr


def test_univ1_skipped_in_stage1_probing(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.delenv("BRAIN_CONSULTANT_MODE", raising=False)
    import worldquant_brain.two_stage_funnel as tsf

    monkeypatch.setattr(tsf, "V8_ECONOMIC_HYPOTHESIS_SEEDS", ())
    funnel = TwoStageAlphaFunnel(tmp_path / "funnel.db")
    batch = funnel.next_batch({"univ1": ["top3000", "top1000", "top500"]}, batch_size=5)
    assert batch == []


def test_pytest_env_isolates_live_sqlite_and_testnet_keys():
    from worldquant_brain.alpha_vault import AlphaVault

    state_db = os.environ.get("STATE_DB_PATH", "")
    vault_db = os.environ.get("ALPHA_VAULT_DB_PATH", "")
    brain_db = os.environ.get("BRAIN_DB_PATH", "")
    auth_state = os.environ.get("BRAIN_AUTH_STATE_PATH", "")
    cookies_path = os.environ.get("BRAIN_SESSION_COOKIES_PATH", "")
    local_state_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "")
    default_vault_db = str(AlphaVault.DEFAULT_DB_PATH)

    assert state_db and "C:\\quant_envs\\state" not in state_db
    assert vault_db and "C:\\quant_envs\\state" not in vault_db
    assert local_state_dir and "antigravity_pytest_" in local_state_dir

    for isolated_path in (state_db, vault_db, brain_db, auth_state, cookies_path, default_vault_db):
        assert isolated_path
        assert "C:\\quant_envs\\state" not in isolated_path
        assert "G:\\我的雲端硬碟" not in isolated_path
        assert pathlib.Path(isolated_path).resolve().parent == pathlib.Path(local_state_dir).resolve()

    for blank_var in (
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "BINANCE_TESTNET_API_KEY",
        "BINANCE_TESTNET_API_SECRET",
        "BITUNIX_API_KEY",
        "BITUNIX_API_SECRET",
        "BRAIN_EMAIL",
        "BRAIN_PASSWORD",
        "ALERT_WEBHOOK_URL",
    ):
        assert os.environ.get(blank_var, "") == ""
