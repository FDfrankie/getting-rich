import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import index_all_project_data as idxer
import query_kb_index as qkb


def test_p126_zero_orphan_indexing_and_5_namespace_search(tmp_path: Path):
    # Create synthetic catalog, vault, and reports
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "BRAIN_官方知識庫與研究紀錄").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    (tmp_path / "research_catalog").mkdir(parents=True, exist_ok=True)

    cat_payload = {
        "operators": [
            {"name": "group_backfill", "category": "Group", "scope": ["REGULAR"], "definition": "group_backfill(x, group, d)", "description": "Backfills NaNs using industry mean"}
        ],
        "regions": {
            "KOR": {"universe": "TOP600", "delays": {"1": {"datasets": [{"id": "model110", "name": "Korea Factor Model", "description": "Underutilized KOR model", "fieldCount": 42, "alphaCount": 0}]}}}
        },
        "unused_zero_alpha_fields_sample": {
            "KOR": {"sample": [{"id": "kor_unused_signal_x", "dataset": "model110", "type": "MATRIX", "coverage": 0.92}]}
        },
    }
    with gzip.open(tmp_path / "data" / "brain_full_authenticated_catalog.json.gz", "wt", encoding="utf-8") as f:
        json.dump(cat_payload, f)

    vault_payload = {
        "alphas": [
            {"alpha_id": "TEST999", "region": "USA", "delay": 1, "tier": "TIER1_CONSULTANT_RESERVE_0FAIL", "sharpe": 2.45, "fitness": 1.95, "turnover": 0.14, "expression": "rank(rd_expense / sales)"}
        ]
    }
    (tmp_path / "BRAIN_官方知識庫與研究紀錄" / "consultant_retest_master_vault.json").write_text(json.dumps(vault_payload), encoding="utf-8")
    (tmp_path / "research_catalog" / "strategy_hypotheses.yaml").write_text("hypothesis: 4h Donchian breakdown captures 60k to 40k crypto crash\n", encoding="utf-8")

    state_dir = tmp_path / "local_state"
    res = idxer.index_all_project_data(root=tmp_path, local_state_dir=state_dir, sync_patch_registry=False)
    assert res["status"] == "OK"
    assert res["namespaces"]["catalog"] >= 3
    assert res["namespaces"]["vault"] == 1
    assert res["namespaces"]["reports"] == 1

    db_path = state_dir / "kb_search_index.sqlite"
    assert len(qkb.search_kb("group_backfill", kb="catalog", index_path=db_path)) == 1
    assert len(qkb.search_kb("kor_unused_signal_x", kb="catalog", index_path=db_path)) == 1
    assert len(qkb.search_kb("TEST999", kb="vault", index_path=db_path)) == 1
    assert len(qkb.search_kb("Donchian crash", kb="reports", index_path=db_path)) == 1
    assert len(qkb.search_kb("model110", kb="all", index_path=db_path)) >= 1
