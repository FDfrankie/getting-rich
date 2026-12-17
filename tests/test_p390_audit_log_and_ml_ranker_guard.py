from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from observability.audit_log import AuditLog, scrub
from us_stock.ml_ranker import USStockMLRanker


def test_p390_audit_log_scrubs_bytes_and_handles_non_mapping_details(tmp_path: Path) -> None:
    assert scrub(b"Bearer secret_tok_123") == "Bearer ***"
    try:
        AuditLog("")
        raise AssertionError("expected ValueError for empty db_path")
    except ValueError:
        pass

    db = tmp_path / "audit.db"
    log = AuditLog(db)
    ev_id = log.write(component=" ", action="run", outcome="ok", details=["Bearer abcdef"])
    assert isinstance(ev_id, str) and len(ev_id) == 32
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT component, details_json FROM audit_events WHERE event_id = ?", (ev_id,)).fetchone()
    assert row is not None
    assert row[0] == "unknown"
    assert json.loads(row[1]) == {"value": ["Bearer ***"]}


def test_p390_ml_ranker_deduplicates_wide_panel_and_rejects_empty_df() -> None:
    try:
        USStockMLRanker.extract_price_features(pd.DataFrame())
        raise AssertionError("expected ValueError for empty DataFrame")
    except ValueError:
        pass

    idx = pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-02"], utc=True)
    df = pd.DataFrame(
        {
            "Open": [10.0, 10.5, 11.0],
            "High": [11.0, 11.5, 12.0],
            "Low": [9.5, 10.0, 10.5],
            "Close": [0.0, 10.0, 11.0],
            "Volume": [100, 200, 300],
        },
        index=idx,
    )
    wide = USStockMLRanker.build_brain_screener_wide_panel({"AAPL": df})
    assert len(wide["close"]) == 2
    assert float(wide["close"].iloc[0, 0]) == 10.0
    assert not np.isinf(wide["returns"].to_numpy()).any()
