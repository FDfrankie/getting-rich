"""P272 tests: Y-row stitching, slashed-zero repair, fragmented line fallback, and seen->recipes migration."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.labs_ocr_bridge import (
    parse_bigfont_checksum_line,
    parse_ocr_leaderboard_text,
)
from worldquant_brain.labs_recipe_transpiler import (
    get_labs_bridge_status,
    ingest_labs_payload,
)


def test_parse_all_four_live_v4_rows_and_slashed_zero_variants() -> None:
    raw = "\n".join([
        "LABS B 352 190 233 5 2 38 37 3 C84",
        "LABS R 254 135 302 3 43 1 0 C59",
        "LABS D 260 154 77 63 41 Ø Q C 13",
        "LABS F 186 144 215 18 82 83 27 3 C79",
    ])
    items = parse_ocr_leaderboard_text(raw)
    assert len(items) == 4
    recipes = {it["recipe"]: it for it in items}
    assert "B|f1=5,f2=2,wb=0.38,a=0.37,m=3" in recipes
    assert "R|sub=3,a=0.43,dir=1,m=0" in recipes
    assert "D|win=63,a=0.41,dir=0,m=0" in recipes
    assert "F|wy=0.18,wc=0.82,wd=0.83,a=0.27,m=3" in recipes
    assert recipes["B|f1=5,f2=2,wb=0.38,a=0.37,m=3"]["sharpe"] == 3.52
    assert recipes["D|win=63,a=0.41,dir=0,m=0"]["turnover"] == 0.077


def test_parse_fragmented_consecutive_lines_fallback() -> None:
    raw = "\n".join([
        "LABS",
        "B 352 190 233 5 2 38 37 3 C84",
        "LABS",
        "R 254 135 302 3 43 1 0 C59",
    ])
    items = parse_ocr_leaderboard_text(raw)
    assert len(items) == 2
    assert items[0]["recipe"] == "B|f1=5,f2=2,wb=0.38,a=0.37,m=3"
    assert items[1]["recipe"] == "R|sub=3,a=0.43,dir=1,m=0"


def test_checksum_still_rejects_corrupted_digits() -> None:
    assert parse_bigfont_checksum_line("LABS B 352 190 233 5 2 38 37 3 C85") is None


def test_seen_to_recipes_registry_migration_preserves_history(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    legacy_reg = {
        "seen": {
            "abc123": {
                "recipe": "F|wy=0.18,wc=0.82,wd=0.83,a=0.27,m=3",
                "expression": "ts_decay_linear(x, 6)",
                "sharpe": 1.86,
                "fitness": 1.44,
                "turnover": 0.215,
                "ingested_at": "2026-12-13T07:25:53+00:00",
            }
        },
        "batches": [
            {"batch_id": "labs_20261213_072553", "count": 1, "created_utc": "2026-12-13T07:25:53+00:00"}
        ],
    }
    (dp / "labs_ingested_recipes.json").write_text(
        json.dumps(legacy_reg, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    st = get_labs_bridge_status(tmp_path)
    assert st["total_ingested"] == 1
    assert st["batches_count"] == 1

    res = ingest_labs_payload(
        {
            "recipes": [
                {"recipe": "F|wy=0.18,wc=0.82,wd=0.83,a=0.27,m=3", "sharpe": 1.86, "fitness": 1.44, "turnover": 0.215},
                {"recipe": "B|f1=5,f2=2,wb=0.38,a=0.37,m=3", "sharpe": 3.52, "fitness": 1.90, "turnover": 0.233},
            ]
        },
        root=tmp_path,
    )
    assert res["ok"] is True
    assert res["skipped_duplicate"] == 1
    assert res["new_written"] == 1
    assert res["total_ingested"] == 2
