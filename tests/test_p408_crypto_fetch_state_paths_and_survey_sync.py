from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from data_persistence import state_paths as sp
from scripts import fetch_historical_crypto as fhc
from worldquant_brain.survey_sync import consolidate_drive_survey_duplicates


def test_p408_fetch_historical_crypto_safe_symbol_filename_and_atomic_write(tmp_path: Path) -> None:
    assert fhc._safe_symbol_filename("SOL/USDT:USDT") == "SOL_USDT_USDT"
    assert fhc._safe_symbol_filename("  BTC/USDT  ") == "BTC_USDT"
    assert ":" not in fhc._safe_symbol_filename("ETH/USDT:USDT")

    idx = pd.date_range("2026-12-17 00:00:00+00:00", periods=3, freq="1h")
    sample_df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [10.0, 11.0, 12.0],
        },
        index=idx,
    )
    sample_df.index.name = "timestamp"

    with patch.object(fhc, "CACHE_DIR", tmp_path), patch.object(
        fhc, "fetch_paginated_ohlcv", return_value=sample_df
    ), patch.object(
        fhc,
        "build_dataset_manifest",
        return_value={"missing_intervals": 0, "sha256": "abc123"},
    ):
        rc = fhc.main(["--symbols", "SOL/USDT:USDT", "--timeframe", "1h", "--days", "1"])

    assert rc == 0
    out_csv = tmp_path / "SOL_USDT_USDT_1h_1d.csv"
    assert out_csv.exists()
    loaded = pd.read_csv(out_csv)
    assert len(loaded) == 3
    assert not list(tmp_path.glob(".tmp_fhc_*"))


def test_p408_state_paths_stripped_env_alias_and_legacy_path(tmp_path: Path) -> None:
    expected = str(tmp_path / "vault_override.db")
    with patch.dict(
        os.environ,
        {"ALPHA_VAULT_DB_PATH": expected, "BRAIN_DB_PATH": ""},
        clear=False,
    ):
        resolved = sp.resolve_sqlite_path(
            "  BRAIN_DB_PATH  ",
            "alpha_vault.db",
            tmp_path / "legacy.db",
        )
    assert resolved == expected

    legacy_file = tmp_path / "plain_legacy.db"
    with patch.dict(
        os.environ,
        {"UNSET_P408_KEY": "", "QUANT_LOCAL_STATE_DIR": ""},
        clear=False,
    ):
        resolved_legacy = sp.resolve_sqlite_path(
            "UNSET_P408_KEY",
            "plain_legacy.db",
            f"  {legacy_file}  ",
        )
    assert resolved_legacy == str(legacy_file)


def test_p408_survey_duplicate_atomic_consolidation(tmp_path: Path) -> None:
    kb_dir = tmp_path / "BRAIN_官方知識庫與研究紀錄"
    kb_dir.mkdir(parents=True)
    primary = kb_dir / "survey_consolidated_latest.json.gz"
    dup = kb_dir / "survey_consolidated_latest (1).json.gz"
    with gzip.open(primary, "wt", encoding="utf-8") as fh:
        json.dump({"entries": [{"title": "old"}]}, fh)
    with gzip.open(dup, "wt", encoding="utf-8") as fh:
        json.dump({"entries": [{"title": "new_1"}, {"title": "new_2"}]}, fh)

    removed = consolidate_drive_survey_duplicates(kb_dir)
    assert "survey_consolidated_latest (1).json.gz" in removed
    assert primary.exists() and not dup.exists()
    with gzip.open(primary, "rt", encoding="utf-8") as fh:
        merged = json.load(fh)
    assert len(merged["entries"]) == 2
