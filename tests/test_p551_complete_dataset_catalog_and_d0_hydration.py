"""Unit & regression tests for P551 100% complete dataset-by-dataset D1+D0 catalog crawler and delay-aware hydration."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import scripts.crawl_brain_full_authenticated_catalog as crawler
import worldquant_brain.miner_service as ms


def test_p551_dataset_by_dataset_crawl_bypasses_10k_cap() -> None:
    ds_fields = {
        "ds_a": [{"id": f"a_{i:04d}", "dataset": {"id": "ds_a"}, "category": {"id": "analyst"}, "type": "MATRIX", "coverage": 0.9, "alphaCount": 0} for i in range(6000)],
        "ds_b": [{"id": f"b_{i:04d}", "dataset": {"id": "ds_b"}, "category": {"id": "fundamental"}, "type": "MATRIX", "coverage": 0.95, "alphaCount": 0} for i in range(4500)],
        "ds_c": [{"id": f"c_{i:04d}", "dataset": {"id": "ds_c"}, "category": {"id": "option"}, "type": "VECTOR", "coverage": 0.85, "alphaCount": 1} for i in range(2000)],
    }

    class _Resp:
        def __init__(self, payload: dict):
            self.status_code = 200
            self.content = b"{}"
            self.headers = {}
            self._p = payload

        def json(self):
            return self._p

    class _Sess:
        def get(self, url, params=None, timeout=25.0):
            p = params or {}
            ds_id = p.get("dataset.id")
            off = int(p.get("offset", 0))
            lim = int(p.get("limit", 50))
            if ds_id:
                rows = ds_fields.get(ds_id, [])
                return _Resp({"count": len(rows), "results": rows[off : off + lim]})
            flat = ds_fields["ds_a"] + ds_fields["ds_b"] + ds_fields["ds_c"]
            capped = flat[:10000]
            return _Resp({"count": 10000, "results": capped[off : off + lim]})

    class _Client:
        session = _Sess()

    ds_meta = [
        {"id": "ds_a", "category": {"id": "analyst"}, "fieldCount": 6000},
        {"id": "ds_b", "category": {"id": "fundamental"}, "fieldCount": 4500},
        {"id": "ds_c", "category": {"id": "option"}, "fieldCount": 2000},
    ]
    rows, total = crawler.crawl_region_all_fields(
        _Client(),
        "https://api.worldquantbrain.com",
        region="USA",
        universe="TOP3000",
        delay=1,
        sleep_sec=0.0,
        datasets=ds_meta,
    )
    assert len(rows) == 12500
    assert total == 12500
    cats = {r["category"] for r in rows}
    assert cats == {"analyst", "fundamental", "option"}


def test_p551_catalog_needs_crawl_detects_truncated_and_preserves_p548_compat(tmp_path: Path) -> None:
    trunc = tmp_path / "trunc.json.gz"
    with gzip.open(trunc, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "regions": {"USA": {"universe": "TOP3000", "delays": {"1": {"datasets": [{"id": "ds1", "fieldCount": 76519}]}, "0": {"datasets": [{"id": "ds0", "fieldCount": 16986}]}}}},
                "all_fields_by_region": {"USA": {"fields": [{"id": "f1"}], "crawled_fields": 10000}},
            },
            fh,
        )
    assert ms._catalog_needs_full_fields_crawl(trunc) is True

    p548_fixture = tmp_path / "p548.json.gz"
    with gzip.open(p548_fixture, "wt", encoding="utf-8") as fh:
        json.dump({"all_fields_by_region": {"USA": {"fields": [{"id": "f1"}]}}}, fh)
    assert ms._catalog_needs_full_fields_crawl(p548_fixture) is False

    complete = tmp_path / "complete.json.gz"
    d1_fields = [{"id": f"d1_{i}", "dataset": "ds1", "type": "MATRIX", "coverage": 0.9} for i in range(100)]
    d0_fields = [{"id": f"d0_{i}", "dataset": "ds0", "type": "MATRIX", "coverage": 0.9} for i in range(50)]
    with gzip.open(complete, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "catalog_schema_version": 2,
                "regions": {"USA": {"universe": "TOP3000", "delays": {"1": {"datasets": [{"id": "ds1", "fieldCount": 100}]}, "0": {"datasets": [{"id": "ds0", "fieldCount": 50}]}}}},
                "all_fields_by_region": {"USA": {"fields": d1_fields, "complete": True, "datasets_crawled": 1}},
                "all_fields_by_region_delay": {
                    "USA|D1": {"fields": d1_fields, "complete": True, "datasets_crawled": 1},
                    "USA|D0": {"fields": d0_fields, "complete": True, "datasets_crawled": 1},
                },
                "crawl_completeness": {"complete": True},
            },
            fh,
        )
    assert ms._catalog_needs_full_fields_crawl(complete) is False


def test_p551_hydrate_region_datasets_isolates_d0_vs_d1(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cat_file = data_dir / "brain_full_authenticated_catalog.json.gz"
    with gzip.open(cat_file, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "catalog_schema_version": 2,
                "all_fields_by_region": {
                    "USA": {
                        "fields": [
                            {"id": "d1_only_rev", "dataset": "fundamental6", "type": "MATRIX", "coverage": 0.95},
                            {"id": "d1_vec_news", "dataset": "news12", "type": "VECTOR", "coverage": 0.80},
                        ]
                    }
                },
                "all_fields_by_region_delay": {
                    "USA|D1": {
                        "fields": [
                            {"id": "d1_only_rev", "dataset": "fundamental6", "type": "MATRIX", "coverage": 0.95},
                            {"id": "d1_vec_news", "dataset": "news12", "type": "VECTOR", "coverage": 0.80},
                        ]
                    },
                    "USA|D0": {
                        "fields": [
                            {"id": "d0_fast_sig", "dataset": "pv1", "type": "MATRIX", "coverage": 0.99},
                            {"id": "d0_opt_vec", "dataset": "option8", "type": "VECTOR", "coverage": 0.88},
                        ]
                    },
                },
                "unused_zero_alpha_fields_sample": {
                    "USA": {"sample": [{"id": "d1_zero_sample", "dataset": "analyst4", "type": "MATRIX", "coverage": 0.9}]}
                },
            },
            fh,
        )
    monkeypatch.setattr(ms, "BASE_DIR", tmp_path)
    monkeypatch.setattr(ms, "resolve_region_fields_cache_path", lambda: tmp_path / "missing_cache.json")

    d0_map = ms.hydrate_region_datasets_from_catalog("USA", delay=0)
    assert "d0_fast_sig" in d0_map.get("pv1", [])
    assert "VEC:d0_opt_vec" in d0_map.get("option8", [])
    assert "fundamental6" not in d0_map
    assert "analyst4" not in d0_map

    d1_map = ms.hydrate_region_datasets_from_catalog("USA", delay=1)
    assert "d1_only_rev" in d1_map.get("fundamental6", [])
    assert "VEC:d1_vec_news" in d1_map.get("news12", [])
    assert "d1_zero_sample" in d1_map.get("analyst4", [])
    assert "option8" not in d1_map
