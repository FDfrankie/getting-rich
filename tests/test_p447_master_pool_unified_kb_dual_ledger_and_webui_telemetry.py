from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

from scripts import kb_pipeline
from web_ui.telemetry_reader import TelemetryReaderMixin
from worldquant_brain import ai_tuned_pool_loader


class _DummyTelemetryReader(TelemetryReaderMixin):
    pass


def test_ai_tuned_pool_loader_prioritizes_master_and_fast_drain(tmp_path: Path) -> None:
    older = tmp_path / "ai_tuned_batch_20261219_0511.json"
    older.write_text("[]\n", encoding="utf-8")
    master = tmp_path / "ai_tuned_batch_master.json"
    master.write_text("[" + (" " * 17000) + "]\n", encoding="utf-8")

    files = ai_tuned_pool_loader._iter_batch_files(tmp_path)
    assert any(f.name == "ai_tuned_batch_master.json" for f in files) and files[-1].name == "ai_tuned_batch_master.json"
    assert ai_tuned_pool_loader.is_ai_tuned_pool_fast_drain_active(tmp_path, min_files=8) is True


def test_unified_kb_shards_ingest(tmp_path: Path) -> None:
    digest = tmp_path / "brain_quant_kb_ai_digest.json"
    digest.write_text(
        json.dumps(
            {
                "state": {"last_legacy_version": "v783", "total_unique_records": 77340},
                "taxonomy_stats": {"by_track": {"Track_A": 1}},
            }
        ),
        encoding="utf-8",
    )
    shard = tmp_path / "brain_quant_kb_shard_brain_and_practitioner.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps(
                {
                    "id": "KB-1",
                    "title": "Decay Turnover Rule",
                    "domain": "WorldQuant_BRAIN_Alphas_Operators",
                    "source": "BRAIN",
                    "year": 2026,
                    "formula_or_rule": "rank(ts_delta(close, 5))",
                    "summary": "Smooth turnover with decay and rank normalization.",
                }
            )
            + "\n"
        )

    extracted: list[dict] = []
    index_docs: list[tuple[str, str, str, str, str, str]] = []
    stats: Counter[str] = Counter()
    section_counts: dict[str, int] = {}
    info = kb_pipeline._ingest_unified_kb_shards(tmp_path, extracted, index_docs, stats, section_counts)

    assert info["digest_file"] == "brain_quant_kb_ai_digest.json"
    assert info["digest_total_unique_records"] == 77340
    assert info["shard_docs_indexed"] == 1
    assert any(doc[1] == "unified_kb_digest" for doc in index_docs)
    assert any(doc[2] == "Decay Turnover Rule" for doc in index_docs)


def test_webui_telemetry_readers_parse_brain_and_crypto_status(tmp_path: Path) -> None:
    (tmp_path / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-19 06:30:00+08:00",
                "pyramid_coverage": {"filled_pyramids": 1, "total_blueprint_pyramids": 30},
                "miner_stats": {"completed": 193, "accepted": 0, "rejected": 195},
                "pending_count": 12,
                "consultant_reserve_count": 91,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-19 06:30:00+08:00",
                "trading_mode": "BINANCE_TESTNET",
                "sqlite": {"total_closes": 22, "win_rate_pct": 36.36, "realized_pnl_usdt": -136.88, "total_fees_usdt": 17.13},
                "exchange": {
                    "trading_mode": "BINANCE_TESTNET",
                    "total_equity_usdt": 4950.4,
                    "active_strategies": ["DonchianTrend4hStrategy", "FibCondProbKLineStrategy"],
                    "monitored_symbols": ["BTC/USDT", "ETH/USDT"],
                    "exchange_income": {"realized_pnl_usdt": 8.18, "commission_usdt": -0.088},
                },
            }
        ),
        encoding="utf-8",
    )

    reader = _DummyTelemetryReader()
    bt = reader.read_brain_pending_telemetry(tmp_path)
    ct = reader.read_crypto_pnl_telemetry(tmp_path)

    assert bt["available"] is True
    assert bt["pyramid_coverage"]["filled_pyramids"] == 1
    assert bt["miner_stats"]["completed"] == 193
    assert bt["pending_count"] == 12

    assert ct["available"] is True
    assert ct["total_equity_usdt"] == 4950.4
    assert ct["sqlite"]["total_closes"] == 22
    assert ct["exchange_income"]["realized_pnl_usdt"] == 8.18
    assert len(ct["active_strategies"]) == 2
