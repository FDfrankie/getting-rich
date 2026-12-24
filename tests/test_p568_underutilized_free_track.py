from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_fake_catalog(tmp_path: Path) -> Path:
    cat = {
        "updated_at_utc": "2026-12-23T18:00:00+00:00",
        "excluded_regions": ["DEU", "GBR"],
        "by_region_delay": {
            "USA_D1": ["u_sig_a", "u_sig_b", "u_vec_c"],
            "ASI_D1": ["asi_sig_a", "asi_sig_b"],
            "EUR_D1": ["eur_sig_a"],
        },
        "by_region_dataset": {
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
            "EUR_D1": {
                "london_sentiment": [
                    {"id": "eur_sig_a", "type": "MATRIX", "coverage": 0.80, "alphaCount": 0, "recommended_jan27": True},
                ],
            },
        },
    }
    cp = tmp_path / "brain_underutilized_catalog.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    return cp


def test_p568_single_dataset_underutilized_gate(tmp_path: Path) -> None:
    from worldquant_brain.underutilized_free_track import is_single_dataset_underutilized_alpha

    cp = _write_fake_catalog(tmp_path)
    ok, ds, is_single = is_single_dataset_underutilized_alpha(
        "group_rank(ts_zscore(u_sig_a, 20) + u_sig_b, subindustry)",
        "USA",
        1,
        catalog_path=cp,
    )
    assert ok is True
    assert ds == "news_sentiment_nlp"
    assert is_single is True

    ok_multi, ds_multi, is_single_multi = is_single_dataset_underutilized_alpha(
        "group_rank(u_sig_a + vec_avg(u_vec_c), industry)",
        "USA",
        1,
        catalog_path=cp,
    )
    assert ok_multi is True
    assert ds_multi is None
    assert is_single_multi is False

    ok_pv, _, _ = is_single_dataset_underutilized_alpha(
        "group_rank(u_sig_a + close, subindustry)",
        "USA",
        1,
        catalog_path=cp,
    )
    assert ok_pv is False

    ok_deu, _, _ = is_single_dataset_underutilized_alpha("rank(u_sig_a)", "DEU", 1, catalog_path=cp)
    ok_gbr, _, _ = is_single_dataset_underutilized_alpha("rank(u_sig_a)", "GBR", 1, catalog_path=cp)
    assert ok_deu is False
    assert ok_gbr is False


def test_p568_free_track_producer_generates_homogeneous_10alpha_batches(tmp_path: Path) -> None:
    from worldquant_brain.consultant_rules import is_quota_free_underutilized_alpha, load_cached_underutilized_fields
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.underutilized_free_track import UnderutilizedFreeTrackProducer, is_verified_quota_free_batch

    cp = _write_fake_catalog(tmp_path)
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)
    assert prod.has_available_catalog() is True

    b_usa = prod.next_batch(batch_size=10, preferred_region="USA")
    assert len(b_usa) == 10
    assert {x["settings"]["region"] for x in b_usa} == {"USA"}
    assert {x["settings"]["delay"] for x in b_usa} == {1}
    assert all(x["stage"] == "UNDERUTILIZED_FREE_D1" for x in b_usa)
    assert all(x["quota_free_underutilized"] is True for x in b_usa)
    assert all(x["theme_multiplier"] == 3.0 for x in b_usa)
    assert is_verified_quota_free_batch(b_usa, catalog_path=cp) is True
    uf_usa = load_cached_underutilized_fields("USA", 1, catalog_path=str(cp))
    for item in b_usa:
        assert is_quota_free_underutilized_alpha(item["expression"], uf_usa) is True
        assert lint_fastexpr(item["expression"], settings=item["settings"], consultant_mode=True).get("ok") is True

    b_asi = prod.next_batch(batch_size=10, preferred_region="ASI")
    assert len(b_asi) == 10
    assert all(x["settings"]["region"] == "ASI" and x["settings"]["maxTrade"] == "ON" for x in b_asi)
    assert is_verified_quota_free_batch(b_asi, catalog_path=cp) is True

    b_vec = prod.next_batch(batch_size=10, preferred_region="USA")
    assert any("vec_avg(u_vec_c)" in x["expression"] for x in b_vec)


def test_p568_miner_service_wires_free_track_and_quota_free_counter() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "UnderutilizedFreeTrackProducer" in src
    assert "UNDERUTILIZED_FREE_D1" in src
    assert 'stats["quota_free_sims"]' in src
    assert "is_verified_quota_free_batch" in src
