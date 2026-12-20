from __future__ import annotations

import gzip
import json
import sqlite3
from collections import Counter
from pathlib import Path

from scripts.kb_pipeline import _find_unified_kb_assets, _ingest_unified_kb_shards
from web_ui.telemetry_reader import TelemetryReaderMixin


class _DummyTelemetry(TelemetryReaderMixin):
    pass


def test_p446_webui_war_room_crypto_guardrails_and_kb_search_assets() -> None:
    root = Path(__file__).resolve().parent.parent
    html = (root / "web_ui" / "static" / "index.html").read_text(encoding="utf-8")
    brain_js = (root / "web_ui" / "static" / "js" / "brain_panel.js").read_text(encoding="utf-8")
    crypto_js = (root / "web_ui" / "static" / "js" / "crypto_panel.js").read_text(encoding="utf-8")
    server_py = (root / "web_ui" / "server.py").read_text(encoding="utf-8")

    assert "default-src 'self'; script-src 'self'; style-src 'self'" in html
    assert "距離 10,000 分還差" not in html
    assert 'id="warRoomPyramid"' in html
    assert 'id="warRoomPowerPool"' in html
    assert 'id="warRoomOsmosis"' in html
    assert 'id="warRoomStage2"' in html
    assert 'id="warRoomAiPoolDepth"' in html
    assert 'id="warRoomAiPoolRate"' in html
    assert 'id="kbSearchInput"' in html
    assert 'id="kbNamespaceSelect"' in html
    assert 'id="btnKbSearch"' in html
    assert 'id="kbSearchResults"' in html

    assert 'id="cryptoRiskGuardrailCard"' in html
    assert 'id="guardrailSlFloor"' in html
    assert 'id="guardrailLeverage"' in html
    assert 'id="guardrailFunding8h"' in html
    assert 'id="guardrailNetCarry"' in html
    assert 'id="cryptoStrategyStatusList"' in html
    assert "結算幣別 USDT" in html
    assert "DonchianTrend4hStrategy" in html
    assert "FibCondProbKLineStrategy" in html
    assert "ConditionalProbRLStrategy" in html
    assert "CrossSectionalStatArbRunner" in html

    assert "/api/brain/war_room" in brain_js
    assert "/api/kb/search" in brain_js
    assert "loadBrainWarRoom" in brain_js
    assert "runKbSearch" in brain_js

    assert "guardrailFunding8h" in crypto_js
    assert "guardrailNetCarry" in crypto_js
    assert "cryptoStrategyStatusList" in crypto_js
    assert "const curr = 'USDT';" in crypto_js

    assert '"/api/brain/war_room"' in server_py
    assert '"/api/kb/search"' in server_py
    assert '"settlement_currency": "USDT"' in server_py


def test_p446_telemetry_reader_war_room_and_guardrails() -> None:
    reader = _DummyTelemetry()
    wr = reader.get_gold_consultant_war_room()
    assert wr["success"] is True
    assert wr["tier"] == "GOLD"
    assert wr["regions_total"] == 13
    assert wr["pyramid"]["master_target"] == 31
    assert "queued_pending" in wr["stage2_full_promote"]
    assert "batch_files" in wr["ai_tuned_pool"]
    assert "drain_per_hour" in wr["ai_tuned_pool"]

    gr = reader.get_crypto_guardrails_telemetry()
    assert gr["settlement_currency"] == "USDT"
    assert gr["hard_sl_floor_pct"] == 1.5
    assert gr["max_total_leverage"] >= 1.0
    assert len(gr["active_strategies"]) >= 1


def test_p446_search_local_kb_temp_fts5(tmp_path: Path) -> None:
    db_path = tmp_path / "kb_search_index.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE kb_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_kb TEXT,
            section_key TEXT,
            title TEXT,
            tags TEXT,
            formula TEXT,
            body TEXT
        )
        """
    )
    conn.execute(
        "CREATE VIRTUAL TABLE kb_fts USING fts5(title, tags, formula, body, content='kb_docs', content_rowid='id')"
    )
    conn.execute(
        "INSERT INTO kb_docs (source_kb, section_key, title, tags, formula, body) VALUES (?, ?, ?, ?, ?, ?)",
        (
            "crypto",
            "CRYPTO_FUNDING_BASIS",
            "Perpetual Funding Carry Filter",
            "CRYPTO funding carry",
            "net_carry = funding_8h - fees",
            "Apply funding rate crowding filter before scaling leverage.",
        ),
    )
    conn.execute(
        "INSERT INTO kb_fts(rowid, title, tags, formula, body) SELECT id, title, tags, formula, body FROM kb_docs"
    )
    conn.commit()
    conn.close()

    reader = _DummyTelemetry()
    res = reader.search_local_kb("funding", kb="crypto", top=5, index_path=db_path)
    assert res["success"] is True
    assert res["count"] == 1
    assert res["results"][0]["source_kb"] == "crypto"
    assert "Funding Carry" in res["results"][0]["title"]

    empty_res = reader.search_local_kb("   ", kb="all", top=5, index_path=db_path)
    assert empty_res["success"] is True
    assert empty_res["count"] == 0


def test_p446_kb_pipeline_digest_and_shard_loaders(tmp_path: Path) -> None:
    digest_payload = {
        "distilled_fastexpr_and_rules_top120": [
            {
                "id": "d1",
                "domain": "WorldQuant_BRAIN_Alphas_Operators",
                "title": "Vector Neutralization Tip",
                "source": "BRAIN",
                "year": 2026,
                "summary": "Reduce crowded factor exposure.",
                "formula_or_rule": "group_rank(vector_neut(ts_rank(close, 20), returns), subindustry)",
            }
        ],
        "domain_highlights_top10_each": {
            "Crypto_Test": [
                {
                    "id": "c1",
                    "title": "Funding Squeeze Rule",
                    "source": "Paper",
                    "year": 2026,
                    "summary": "Filter extreme 8h funding rates.",
                    "formula_or_rule": "funding_rate_8h < 0.0005",
                }
            ]
        },
    }
    (tmp_path / "brain_quant_kb_ai_digest.json").write_text(
        json.dumps(digest_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    shard_path = tmp_path / "brain_quant_kb_shard_brain_and_practitioner.jsonl.gz"
    shard_rows = [
        {
            "id": "s1",
            "track": "BRAIN",
            "domain": "WorldQuant_BRAIN_Alphas_Operators",
            "title": "Shard Formula Entry",
            "source": "Journal",
            "year": 2026,
            "summary": "Clean Gold-safe formula from unified shard.",
            "formula_or_rule": "rank(-ts_delta(close, 5))",
            "origin_volume": "v783",
        },
        {
            "id": "s2",
            "track": "BRAIN",
            "domain": "WorldQuant_BRAIN_Alphas_Operators",
            "title": "Vector Neutralization Tip",
            "source": "BRAIN",
            "year": 2026,
            "summary": "Duplicate of digest entry.",
            "formula_or_rule": "group_rank(vector_neut(ts_rank(close, 20), returns), subindustry)",
            "origin_volume": "v783",
        },
    ]
    with gzip.open(shard_path, "wt", encoding="utf-8") as gz:
        for row in shard_rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")

    extracted: list[dict] = []
    index_docs: list[tuple[str, str, str, str, str, str]] = []
    stats: Counter[str] = Counter()
    section_counts: dict[str, int] = {}

    digest_p, shard_ps = _find_unified_kb_assets(tmp_path)
    assert digest_p is not None and digest_p.name == "brain_quant_kb_ai_digest.json"
    assert len(shard_ps) == 1 and shard_ps[0].name == shard_path.name

    info = _ingest_unified_kb_shards(tmp_path, extracted, index_docs, stats, section_counts)
    assert info["digest_file"] == "brain_quant_kb_ai_digest.json"
    assert info["shard_files"] == [shard_path.name]
    assert info["shard_docs_indexed"] == 2
    assert section_counts.get("unified_kb_digest") == 1
    assert section_counts.get(shard_path.stem) == 2
    assert len(index_docs) >= 3
    assert any("rank(-ts_delta(close, 5))" in r["expression"] for r in extracted)
