from __future__ import annotations

import json
from pathlib import Path

from notifications import line_bot_handler as lbh
from worldquant_brain.underutilized_free_track import (
    UnderutilizedFreeTrackProducer,
    is_single_dataset_underutilized_alpha,
    is_verified_quota_free_batch,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_p571_catalog(tmp_path: Path) -> Path:
    cat = {
        "updated_at_utc": "2026-12-24T05:15:00+00:00",
        "excluded_regions": ["DEU", "GBR"],
        "by_region_delay": {
            "USA_D0": ["d0_sig_a", "d0_sig_b"],
            "IND_D1": ["pv70_ibeseps_relation", "ind_clean_a", "ind_letter_rating_val"],
        },
        "by_region_dataset": {
            "USA_D0": {
                "ai_news_scores": [
                    {"id": "d0_sig_a", "type": "MATRIX", "coverage": 0.95, "alphaCount": 0, "recommended_jan27": False},
                    {"id": "d0_sig_b", "type": "MATRIX", "coverage": 0.90, "alphaCount": 1, "recommended_jan27": False},
                ],
            },
            "IND_D1": {
                "pv70": [
                    {"id": "pv70_ibeseps_relation", "type": "VECTOR", "coverage": 0.90, "alphaCount": 0, "recommended_jan27": False},
                ],
                "model36": [
                    {"id": "ind_letter_rating_val", "type": "MATRIX", "coverage": 0.95, "alphaCount": 0, "recommended_jan27": False},
                    {"id": "ind_clean_a", "type": "MATRIX", "coverage": 0.92, "alphaCount": 0, "recommended_jan27": False},
                ],
            },
        },
    }
    cp = tmp_path / "brain_underutilized_catalog.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    return cp


def test_p571_usa_d0_free_track_and_decay_cap(tmp_path: Path) -> None:
    cp = _write_p571_catalog(tmp_path)
    ok, ds, is_single = is_single_dataset_underutilized_alpha(
        "group_rank(ts_zscore(d0_sig_a, 20), subindustry)",
        "USA",
        0,
        catalog_path=cp,
    )
    assert ok is True
    assert ds == "ai_news_scores"
    assert is_single is True

    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)
    batch = prod.next_batch(batch_size=10, preferred_region="USA", preferred_delay=0)
    assert len(batch) == 10
    assert all(x["settings"]["region"] == "USA" for x in batch)
    assert all(x["settings"]["delay"] == 0 for x in batch)
    assert all(int(x["settings"]["decay"]) <= 4 for x in batch)
    assert all(x["stage"] == "UNDERUTILIZED_FREE_D0" for x in batch)
    assert all(x["track_hint"] == "EXPERT_USA_D0" for x in batch)
    assert is_verified_quota_free_batch(batch, catalog_path=cp) is True


def test_p571_banned_pv70_and_bad_field_substrings_filtered(tmp_path: Path) -> None:
    cp = _write_p571_catalog(tmp_path)
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)
    batch = prod.next_batch(batch_size=10, preferred_region="IND", preferred_delay=1)
    assert len(batch) > 0
    assert all(x["dataset_id"] != "pv70" for x in batch)
    assert all("letter_rating" not in x["expression"] for x in batch)
    assert all("ind_clean_a" in x["expression"] for x in batch)


def test_p571_submit_api_p296_typo_fixed_and_miner_backoff_tightened() -> None:
    sub_src = (ROOT / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert "callable(_p296_fn)" not in sub_src
    assert "callable(_p296_tel_bonus_fn)" in sub_src
    miner_src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "backoff_schedule=(2.0,) if not infinite else (30.0, 120.0, 300.0)" in miner_src


def test_p571_line_report_cumulative_quota_free_sims(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    rec = lbh._update_and_load_cumulative_miner_stats(
        dp,
        {"batches": 5, "mined": 50, "completed": 40, "seeds_promoted": 2, "accepted": 1, "failed": 10, "quota_free_sims": 30},
    )
    assert rec["totals"]["quota_free_sims"] == 30
    rec2 = lbh._update_and_load_cumulative_miner_stats(
        dp,
        {"batches": 2, "mined": 20, "completed": 15, "seeds_promoted": 1, "accepted": 0, "failed": 5, "quota_free_sims": 12},
    )
    assert rec2["totals"]["quota_free_sims"] == 42
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-24 13:15:00+08:00",
                "pending_count": 1,
                "pending_alphas": [
                    {"alpha_id": "A1", "sharpe": 2.0, "fitness": 1.4, "turnover": 0.12, "score": 68.0, "region": "USA"},
                ],
                "miner_stats": {
                    "batches": 2,
                    "mined": 20,
                    "completed": 15,
                    "seeds_promoted": 1,
                    "accepted": 0,
                    "failed": 5,
                    "quota_free_sims": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    rep = lbh._build_profit_report(tmp_path, state_dir=dp)
    assert "含免費 42 支" in rep
    assert "免費 42" in rep
