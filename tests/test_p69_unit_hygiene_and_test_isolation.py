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
    state_db = os.environ.get("STATE_DB_PATH", "")
    vault_db = os.environ.get("ALPHA_VAULT_DB_PATH", "")
    assert state_db and "C:\\quant_envs\\state" not in state_db
    assert vault_db and "C:\\quant_envs\\state" not in vault_db
    assert os.environ.get("BINANCE_TESTNET_API_KEY", "") == ""
    assert os.environ.get("BINANCE_TESTNET_API_SECRET", "") == ""
