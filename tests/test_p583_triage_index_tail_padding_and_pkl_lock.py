from __future__ import annotations

import json
import os
import pickle
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain import ai_tuned_pool_loader as loader
from worldquant_brain import ai_tuned_triage_index as triage
from worldquant_brain import local_alpha_prescreener as prescreener
from worldquant_brain import miner_service as ms
from worldquant_brain.underutilized_free_track import (
    UnderutilizedFreeTrackProducer,
    count_verified_quota_free_items,
)


def _write_fake_catalog(tmp_path: Path) -> Path:
    cat = {
        "updated_at_utc": "2026-12-27T00:00:00+00:00",
        "excluded_regions": ["DEU", "GBR"],
        "by_region_delay": {
            "USA_D0": ["d0_clean_a", "d0_clean_b", "d0_dead_x"],
            "USA_D1": ["u_sig_a", "u_sig_b", "u_vec_c"],
            "ASI_D1": ["asi_sig_a", "asi_sig_b"],
        },
        "by_region_dataset": {
            "USA_D0": {
                "news_sentiment_dl": [
                    {"id": "d0_clean_a", "type": "MATRIX", "coverage": 0.9, "alphaCount": 0, "recommended_jan27": True},
                    {"id": "d0_clean_b", "type": "MATRIX", "coverage": 0.88, "alphaCount": 1, "recommended_jan27": True},
                ],
                "ai_news_scores": [
                    {"id": "d0_dead_x", "type": "MATRIX", "coverage": 0.9, "alphaCount": 0, "recommended_jan27": True},
                ],
            },
            "USA_D1": {
                "news_sentiment_nlp": [
                    {"id": "u_sig_a", "type": "MATRIX", "coverage": 0.9, "alphaCount": 1, "recommended_jan27": True},
                    {"id": "u_sig_b", "type": "MATRIX", "coverage": 0.85, "alphaCount": 2, "recommended_jan27": True},
                ],
                "other546": [
                    {"id": "u_vec_c", "type": "VECTOR", "coverage": 0.8, "alphaCount": 0, "recommended_jan27": True},
                ],
            },
            "ASI_D1": {
                "ai_news_scores": [
                    {"id": "asi_sig_a", "type": "MATRIX", "coverage": 0.88, "alphaCount": 0, "recommended_jan27": True},
                    {"id": "asi_sig_b", "type": "MATRIX", "coverage": 0.82, "alphaCount": 1, "recommended_jan27": True},
                ],
            },
        },
    }
    cp = tmp_path / "brain_underutilized_catalog.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    return cp


def test_p583_pkl_atomic_write_retries_winerror5_and_cleans_tmp(tmp_path: Path) -> None:
    dst = tmp_path / "brain_surrogate_prescreener.pkl"
    payload = pickle.dumps({"ok": True, "score": 0.77}, protocol=pickle.HIGHEST_PROTOCOL)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, target):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError(13, "Access is denied", None, 5)
        return real_replace(src, target)

    with patch("worldquant_brain.local_alpha_prescreener.os.replace", side_effect=flaky_replace), patch(
        "worldquant_brain.local_alpha_prescreener.time.sleep"
    ):
        prescreener._atomic_write_bytes(dst, payload, max_retries=6, base_delay=0.01)

    assert calls["n"] == 4
    assert dst.is_file()
    assert pickle.loads(dst.read_bytes()) == {"ok": True, "score": 0.77}
    assert list(tmp_path.glob("*.tmp")) == []


def test_p583_pkl_atomic_write_exhausted_cleans_tmp_and_raises(tmp_path: Path) -> None:
    dst = tmp_path / "brain_surrogate_prescreener.pkl"

    def always_deny(src, target):
        raise PermissionError(13, "Access is denied", None, 5)

    with patch("worldquant_brain.local_alpha_prescreener.os.replace", side_effect=always_deny), patch(
        "worldquant_brain.local_alpha_prescreener.time.sleep"
    ):
        with pytest.raises(PermissionError):
            prescreener._atomic_write_bytes(dst, b"abc", max_retries=3, base_delay=0.01)

    assert not dst.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_p583_pkl_read_retries_transient_permission_error(tmp_path: Path) -> None:
    src = tmp_path / "model.pkl"
    expected = pickle.dumps({"version": 583}, protocol=pickle.HIGHEST_PROTOCOL)
    src.write_bytes(expected)
    real_open = Path.open
    attempts = {"n": 0}

    def flaky_open(self, mode="r", *args, **kwargs):
        if self == src and "rb" in str(mode):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise PermissionError(13, "Sharing violation", None, 32)
        return real_open(self, mode, *args, **kwargs)

    with patch.object(Path, "open", flaky_open), patch(
        "worldquant_brain.local_alpha_prescreener.time.sleep"
    ):
        blob = prescreener._read_bytes_with_retry(src, max_retries=5, base_delay=0.01)

    assert attempts["n"] == 3
    assert pickle.loads(blob) == {"version": 583}


def test_p583_tail_padding_homogeneity_and_mixed_per_alpha_count(tmp_path: Path) -> None:
    cp = _write_fake_catalog(tmp_path)
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)

    pad_d0 = prod.next_padding_items(
        region="USA",
        delay=0,
        universe="TOP3000",
        simulation_mode="QUICK",
        needed=6,
    )
    assert len(pad_d0) == 6
    assert all(it["dataset_id"] != "ai_news_scores" for it in pad_d0)
    assert all(it["settings"]["region"] == "USA" and it["settings"]["delay"] == 0 and it["settings"]["universe"] == "TOP3000" for it in pad_d0)
    assert all(it["settings"]["simulationMode"] == "QUICK" and it["tail_padded"] is True for it in pad_d0)

    assert prod.next_padding_items(region="DEU", delay=1, universe="TOP3000", needed=4) == []
    assert prod.next_padding_items(region="USA", delay=1, universe="TOP500", needed=4) == []

    reg_batch = [
        {
            "expression": f"winsorize(zscore(ts_rank(close, {w})), std=3.0)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "QUICK", "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
            "stage": "AI_TUNED_QUICK",
            "status": "COMPLETE",
        }
        for w in (5, 10, 15, 20)
    ]
    padded_batch, added = ms._apply_underutilized_tail_padding(
        reg_batch,
        target_size=10,
        underutil_producer=prod,
        exclude_regions=("DEU", "GBR"),
    )
    assert added == 6
    assert len(padded_batch) == 10
    assert {it["settings"]["region"] for it in padded_batch} == {"USA"}
    assert {it["settings"]["universe"] for it in padded_batch} == {"TOP3000"}
    assert {it["settings"]["delay"] for it in padded_batch} == {1}
    assert {it["settings"]["simulationMode"] for it in padded_batch} == {"QUICK"}

    mixed_with_rl = list(padded_batch)
    mixed_with_rl[4] = dict(mixed_with_rl[4], status="RATE_LIMITED", error="429 Too Many Requests")
    assert count_verified_quota_free_items(padded_batch, catalog_path=cp, exclude_rate_limited=True) == 6
    assert count_verified_quota_free_items(mixed_with_rl, catalog_path=cp, exclude_rate_limited=True) == 5


def test_p583_adaptive_free_track_cadence_regimes() -> None:
    abundant_turns = [
        ms.resolve_p583_free_track_cadence(t, conserve_mode=False, effective_sims_done=2000, daily_quota_soft_cap=25000, local_free_only=True)
        for t in range(10)
    ]
    assert all(r["regime"] == "ABUNDANT" and r["cadence_mod"] == 10 for r in abundant_turns)
    assert sum(1 for r in abundant_turns if r["full_free_turn"]) == 1

    tight_turns = [
        ms.resolve_p583_free_track_cadence(t, conserve_mode=False, effective_sims_done=16000, daily_quota_soft_cap=25000, local_free_only=True)
        for t in range(6)
    ]
    assert all(r["regime"] == "TIGHTENING" and r["cadence_mod"] == 3 for r in tight_turns)
    assert sum(1 for r in tight_turns if r["full_free_turn"]) == 2

    conserve = ms.resolve_p583_free_track_cadence(0, conserve_mode=True, effective_sims_done=100, daily_quota_soft_cap=25000)
    assert conserve["regime"] == "CONSERVE"
    assert conserve["full_free_turn"] is True


def test_p583_triage_index_classification_zero_pruning_and_loader_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True)
    vault_db = tmp_path / "alpha_vault.db"
    idx_db = tmp_path / "ai_tuned_triage_index.sqlite"
    rep_json = tmp_path / "ai_tuned_triage_report.json"
    fb_json = tmp_path / "failed_checks_feedback.json"

    with closing(sqlite3.connect(str(vault_db))) as conn:
        conn.execute(
            "CREATE TABLE funnel_reference_db (sim_hash TEXT, expression TEXT, skeleton TEXT, settings_json TEXT, dataset_id TEXT, probe TEXT, stage TEXT, alpha_id TEXT, outcome TEXT, reason TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, updated_at TEXT)"
        )
        conn.execute(
            "INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "h_vault",
                "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)",
                "",
                json.dumps({"region": "USA", "delay": 1}),
                "fundamental6",
                "",
                "STAGE1",
                "A0",
                "REJECTED",
                "LOW_SHARPE",
                0.5,
                0.2,
                0.1,
                0.0,
                "2026-12-26T00:00:00+00:00",
            ),
        )
        conn.commit()

    fb_json.write_text(
        json.dumps(
            {
                "recent_failures": [
                    {
                        "alpha_id": "FC1",
                        "status": "FAILED_CORR",
                        "region": "EUR",
                        "failed_codes": ["SELF_CORRELATION"],
                        "settings": {"region": "EUR", "delay": 1},
                        "expression": "rank(ts_decay_linear(crowded_eur_field_a, 10))",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    items = [
        {
            "expression": "winsorize(zscore(ts_rank(fnd110_bad_field, 20)), std=3.0)",
            "dataset_id": "fundamental110",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
        },
        {
            "expression": "winsorize(zscore(ts_rank(close, 700)), std=3.0)",
            "dataset_id": "pv1",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
        },
        {
            "expression": "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
        },
        {
            "expression": "rank(ts_decay_linear(crowded_eur_field_a, 10))",
            "dataset_id": "model10",
            "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
        },
        {
            "expression": "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 2, "neutralization": "CROWDING", "truncation": 0.04},
        },
        {
            "expression": "winsorize(zscore(ts_rank(sales_growth_clean_b, 20)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "GLB", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "CROWDING", "truncation": 0.05},
        },
        {
            "expression": "rank(ebitda)",
            "dataset_id": "fundamental6",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
        },
    ]
    bf = pool_dir / "ai_tuned_batch_20261227_test.json"
    raw_bytes_before = json.dumps({"batch_id": "b_test", "candidates": items}, indent=2).encode("utf-8")
    bf.write_bytes(raw_bytes_before)

    report = triage.build_ai_tuned_triage_index(
        pool_dir=pool_dir,
        vault_db_path=vault_db,
        index_path=idx_db,
        report_path=rep_json,
        feedback_path=fb_json,
        surrogate_model_dir=tmp_path / "no_models",
    )

    assert bf.read_bytes() == raw_bytes_before
    assert report["tier_counts"]["X"] == 3
    assert report["tier_counts"]["C"] == 1
    assert report["tier_counts"]["A"] == 2
    assert report["tier_counts"]["B"] == 1
    assert report["top_tier_x_reasons"].get("X:POISON_FND110") == 1
    assert report["top_tier_x_reasons"].get("X:LONG_TS_WINDOW_600") == 1
    assert report["top_tier_x_reasons"].get("X:VAULT_AST_CLONE") == 1
    assert report["top_tier_c_reasons"].get("C:FAILED_CORR_FIELD_OVERLAP") == 1

    new_bf = pool_dir / "ai_tuned_batch_20261227_newdrop.json"
    new_bf.write_text(
        json.dumps(
            {
                "batch_id": "b_new",
                "candidates": [
                    {
                        "expression": "winsorize(zscore(ts_rank(fresh_unindexed_d0_sig, 20)), std=3.0)",
                        "dataset_id": "fundamental2",
                        "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 2, "neutralization": "FAST", "truncation": 0.04},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("BRAIN_AI_TRIAGE_ENABLED", "1")
    monkeypatch.setenv("BRAIN_AI_TRIAGE_ALLOW_TIER_C", "0")
    out = loader.load_ai_tuned_pool_batch(
        vault_db,
        limit=10,
        pool_dir=pool_dir,
        triage_index_path=idx_db,
        max_surrogate_corr_risk=0.0,
        enable_pre_sim_guard=False,
        enable_ast_pruner=False,
    )
    assert out
    assert all(x["triage_tier"] in ("A", "NEW") for x in out)
    exprs = {x["expression"] for x in out}
    assert "winsorize(zscore(ts_rank(fnd110_bad_field, 20)), std=3.0)" not in exprs
    assert "winsorize(zscore(ts_rank(close, 700)), std=3.0)" not in exprs
    assert "rank(ts_decay_linear(crowded_eur_field_a, 10))" not in exprs
    assert "winsorize(zscore(ts_rank(fresh_unindexed_d0_sig, 20)), std=3.0)" in exprs
    assert "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)" in exprs

    missing_lookup = triage.load_triage_index_lookup(tmp_path / "does_not_exist.sqlite")
    assert missing_lookup == {}
