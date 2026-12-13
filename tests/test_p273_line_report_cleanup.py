"""P273 tests: remove BRAIN Reserve line from LINE report & read merged recipes+seen in Labs summary."""
from __future__ import annotations

import json
from pathlib import Path

from notifications.line_bot_handler import (
    _build_report_glossary,
    _format_labs_bridge_oneliner,
    _load_labs_bridge_summary,
    _build_profit_report,
)


def test_labs_bridge_summary_reads_new_recipes_and_legacy_seen(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    ledger = {
        "seen": {
            "h1": {"recipe": "F|wy=0.5,wc=0.5,wd=0.1,a=0.2", "sharpe": 2.1, "fitness": 1.5, "turnover": 0.2},
        },
        "recipes": {
            "F|wy=0.5,wc=0.5,wd=0.1,a=0.2": {"sharpe": 2.1, "fitness": 1.5, "turnover": 0.2, "ingested_at_utc": "2026-12-13T07:25:00+00:00"},
            "B|f1=2,f2=5,wb=0.34,a=0.24,m=3": {"sharpe": 3.25, "fitness": 1.64, "turnover": 0.439, "ingested_at_utc": "2026-12-13T14:11:00+00:00"},
        },
        "batches": [
            {"file": "ai_tuned_batch_labs_20261213_141100.json", "count": 1, "created_utc": "2026-12-13T14:11:00+00:00"}
        ],
    }
    (dp / "labs_ingested_recipes.json").write_text(
        json.dumps(ledger, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    summary = _load_labs_bridge_summary(tmp_path)
    assert summary["total_ingested"] == 2
    assert summary["best_sharpe"] == 3.25
    oneliner = _format_labs_bridge_oneliner(tmp_path)
    assert "已收件 2 支" in oneliner
    assert "S=+3.25" in oneliner


def test_line_report_and_glossary_omit_brain_reserve(tmp_path: Path) -> None:
    glossary = _build_report_glossary()
    assert "BRAIN Reserve" not in glossary

    report = _build_profit_report(root=tmp_path, state_dir=None)
    assert "BRAIN Reserve" not in report
    assert "BRAIN Pending" in report
    assert "Labs 橋接" in report
